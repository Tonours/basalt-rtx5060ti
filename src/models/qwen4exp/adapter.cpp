// Flash-Next adapter. Decode, prefill and the drafter stay on the engine's own paths (core/verify, prefill,
// mtp); this adapter owns the architecture guard, the geometry and the side-table/tokenizer descriptions.
#include "basalt/model/memory_plan.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "models/qwen4exp/adapter.hpp"
#include "models/qwen4exp/cli/options.hpp"
#include "models/qwen4exp/load/engine_local.hpp"
#include "models/qwen4exp/meta.hpp"
#include "models/qwen4exp/reads_beside.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "unicode_flags.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "basalt/core/elastic_kv.hpp"

#ifdef BASALT_QWEN4EXP_HAS_KERNEL_STACK
#include "models/qwen4exp/kernel_stack.hpp"
#endif

namespace basalt::models::qwen4exp {
namespace {

constexpr const char* kPrefix = "qwen4exp.";

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "qwen4exp"; }

    std::string validate(const GgufFile& g) const override { return validate_meta(g); }

    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    std::optional<int> run(program::CommonOptions& o, std::vector<program::GpuCard>& cards) const override {
        if (o.gpus.mode == program::GpuMode::Tensor && o.batch > 1 && o.gpus.cards.size() == 2 &&
            !o.gpus.cards[0].tensor_keep) {
            // Choose the largest viable prefix that leaves both cards room for every expert half.
            // Do this before engine_run reloads the full expert layout for the weight reader.
            o.plan_spec = planned_spec(o);
            model::MemoryAsk ask;
            ask.o = &o;
            ask.req.paths = {o.model};
            ask.req.ple_io = o.ple_io;
            ask.kv = o.kv;
            ask.context = o.max_context;
            ask.host_available = platform::available_memory();
            ask.host_pinnable = platform::known_pinnable_memory();
            for (const auto& c : o.gpus.cards) ask.cards.push_back({c.device, c.index, c.free, c.info.vram});
            const int requested = o.batch;
            std::string why;
            for (; o.batch > 1; --o.batch) {
                model::MemoryPlan plan;
                plan_memory(ask, plan);
                if (!plan.reason.empty()) {
                    log::error("basalt generate", "tensor slot plan: %s", plan.reason.c_str());
                    return 1;
                }
                if (plan.cards.size() == 2 && plan.fits_full()) {
                    for (size_t i = 0; i < 2; ++i) o.gpus.cards[i].tensor_keep = plan.cards[i].tensor_keep;
                    break;
                }
                why = plan.why;
            }
            if (requested != o.batch)
                log::warn("basalt generate", "tensor: %d of %d slots admitted before load: %s", o.batch, requested, why.c_str());
        }
        return run_engine(static_cast<Options&>(o), cards);
    }

    model::KvFormats kv_formats() const override { return qwen4exp::kv_formats(); }

    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { qwen4exp::plan_memory(ask, out); }

    int max_slots() const override { return kernels::kMaxBatchSlots; }   // a round of more slots runs several batch windows
    // The slots are state slots while the K/V backs from the elastic KV (the expert cache's tail gives way to cells as a
    // conversation grows): every slot costs its recurrent state and its first cells, and the cache is sized for one
    // conversation of the whole context.  A start whose K/V is not elastic (a layer split, --kv-resident, --vram-elastic,
    // or a context the elastic base covers) holds every slot's cells whole.
    bool pooled_slots(const program::CommonOptions& o) const override {
        const size_t gb = o.gpu_mode.find_first_not_of(" \t"), ge = o.gpu_mode.find_last_not_of(" \t");
        const bool split = gb != std::string::npos &&
                           (o.gpu_mode.compare(gb, ge - gb + 1, "split") == 0 ||
                            o.gpu_mode.compare(gb, ge - gb + 1, "tensor") == 0);   // (--gpu-mode, as given)
        const bool elastic = !split && o.kv_resident == 0 && !static_cast<const Options&>(o).vram_elastic &&
                             o.max_context > core::kElasticKvBaseBatch;
        return elastic;
    }
    // on one card a read goes beside the windows while every expert is on the card (Engine::read_beside_ok); else the prompt
    // path lends the expert cache's tail and the CPU pool, which the windows use, and reads between them. A start that runs
    // an MTP drafter, streams K/V from host memory, caps the expert cache, or whose experts and fixed weights cannot fit on
    // the card never reads beside them, so it keeps lazy kernel loading (read_beside_ok asks for the eager one).
    bool reads_beside(const program::CommonOptions& o) const override {
        const auto& qo = static_cast<const Options&>(o);
        SingleCardBesideInputs in;
        in.multi_gpu_mode = o.gpu_mode.find_first_not_of(" \t") != std::string::npos;
        in.mtp_active = qo.drafter == "mtp" || qo.drafter == "dmtp";
        in.expert_cache_cap = o.expert_cache;
        in.kv_resident = o.kv_resident;
        in.max_context = o.max_context;
        in.kv_resident_min = core::qsa_kv_resident_min();
        if (!single_card_may_read_beside(in)) return false;
        return single_card_pack_fits_beside(qo, in);
    }
    // the prompt path's Gemm handles (prefill/gemm.cu) and the image encoder's set their workspace after their stream
    bool blas_own_workspaces() const override { return true; }
#ifdef BASALT_QWEN4EXP_HAS_KERNEL_STACK
    size_t kernel_stack_limit_bytes() const override { return measured_kernel_stack_bytes(); }
#endif

    // peer: the main card, kDmMaxX peers with their own rings and one more; split: one stage per card (SplitDrive);
    // tensor: two cards, each with half of every layer (experts split along their ff rows)
    program::GpuModes gpu_modes() const override { return {kernels::kDmMaxX + 2, engine_local::SplitDrive::kMax, 2, true}; }

    // pinned tiers; without --resident-experts a pack larger than free RAM is refused
    const char* quality_flags() const override { return "--spec 5 --adapt-swaps 0 --peer-adapt-swaps 0 --resident-experts"; }
    int quality_window() const override { return 0; }

    // Qwen4-35B-A3B is the 2048-wide shape with routed experts
    std::vector<model::SideTableSpec> side_tables(const model::ModelDesc&) const override {
        return {{model::SideTableSpec::Kind::Ple, "per_layer_token_embd.weight", 0, 0}};
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "qwen"}; }

    PreTokenizer pretokenizer() const override { return {"qwen35", program::tokenizer::pretok_qwen35}; }
    // Qwen4 packs name `qwen4`: Qwen3.5's split, tiktoken-encoded (a piece that is a vocabulary entry is that token)
    std::vector<PreTokenizer> pretokenizers() const override {
        return {pretokenizer(), {"qwen4", program::tokenizer::pretok_qwen35, true}};
    }

    model::TokenNames token_names() const override { return program::qwen_token_names(); }

    program::grammar::ToolForm tool_form() const override { return program::qwen_tool_form(); }

    std::unique_ptr<program::CommonOptions> make_options() const override { return std::make_unique<Options>(); }
    bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs& args, program::CommonOptions& o,
                    int& code) const override {
        return qwen4exp::apply_flag(row, value, args, static_cast<Options&>(o), code);
    }
    // The verifier includes the extra rows for prompt lookup. A pack's drafter defaults to 8.
    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? cli::lookup_window(o).value_or(o.spec) : 0;
        core::ModelFile file;
        std::string err;
        if (o.model.empty() || !file.open(o.model, err)) return 0;
        core::ModelSources srcs;
        core::model_sources(file, srcs);
        return !srcs.dflash2.empty() || (!srcs.mtp_dense.empty() && !srcs.mtp_dense_index.empty() && !srcs.mtp_experts.empty()) ? 8 : 0;
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        return qwen4exp::finish_flags(static_cast<Options&>(o));
    }

private:
    // Asked before any CUDA call. Keeps true when the pack or the card's memory cannot be read.
    static bool single_card_pack_fits_beside(const Options& o, SingleCardBesideInputs in) {
        program::GpuSpec spec;
        core::ModelFile file;
        std::string err;
        if (o.model.empty() || !program::parse_gpu_spec(o.gpu, spec, err) || !file.open(o.model, err)) return true;
        const bool spec_on = !o.spec_given || o.spec >= 2;
        const bool has_dflash2 = !file.range("dflash2").empty();
        const bool has_mtp = !file.range("mtp/dense").empty() && !file.range("mtp/dense.index").empty() &&
                             !file.range("mtp/experts").empty();
        if (o.drafter.empty() && spec_on && !has_dflash2 && has_mtp) {
            in.mtp_active = true;
            return false;
        }
        bool known = false;
        const std::vector<program::GpuCard> visible = program::visible_gpus(known);
        const program::GpuChoice choice = program::choose_gpus(spec, program::GpuMode::One, "", visible, known);
        if (choice.error.empty() && !choice.cards.empty() && (size_t) choice.cards[0] < visible.size())
            in.card_vram = visible[(size_t) choice.cards[0]].vram;
        in.experts_bytes = file.range("experts").size();
        in.head_bytes = file.range("head_i8").size();
        in.hc_bytes = file.range("hc_fp8").size();
        if (file.load_meta(err)) {
            const core::Json& meta = file.meta();
            if (const core::Json* kv = meta.get("gguf_kv")) {
                const core::Json* nl = kv->get("qwen4exp.block_count");
                const core::Json* ne = kv->get("qwen4exp.expert_count");
                if (nl && ne) in.total_experts = (int64_t) nl->u64() * (int64_t) ne->u64();
            }
            const core::Json* tensors = meta.get("tensors");
            auto tensor_bytes = [&](const char* name) -> uint64_t {
                const core::Json* t = tensors ? tensors->get(name) : nullptr;
                const core::Json* b = t ? t->get("bytes") : nullptr;
                return b ? b->u64() : 0;
            };
            const core::Json* di = meta.get("dense_i8");
            if (const core::Json* dt = di ? di->get("tensors") : nullptr; dt && dt->is_object()) {
                for (const auto& [name, e] : dt->members) {
                    if (name.rfind("mtp.", 0) == 0) continue;
                    const core::Json* ni = e.get("in");
                    const core::Json* no = e.get("out");
                    if (ni && no) in.dense_proj_bytes += ni->u64() * no->u64();
                }
            }
            const core::Json* ds = meta.get("dense_stq");
            if (const core::Json* sec = ds ? ds->get("section") : nullptr; sec && sec->is_string())
                in.dense_proj_bytes += file.range(sec->s).size();
            if (in.dense_proj_bytes == 0 && tensors != nullptr) {
                const uint64_t dense = file.range("dense").size();
                const uint64_t host_emb = tensor_bytes("token_embd.weight") + tensor_bytes("per_layer_token_embd.weight");
                if (dense > host_emb) in.dense_proj_bytes = dense - host_emb;
            }
            if (in.head_bytes == 0 && (di != nullptr || ds != nullptr)) in.head_bytes = tensor_bytes("output.weight");
            if (in.hc_bytes == 0) in.hc_bytes = file.range("hc8").size();
            if (has_dflash2 && spec_on && (o.drafter.empty() || o.drafter == "dflash2")) {
                if (const core::Json* d2 = meta.get("dflash2")) {
                    const core::Json* d2t = d2->get("tensors");
                    const core::Json* cb = d2t ? d2t->get("candidate_selector.predecessor_codebook") : nullptr;
                    const core::Json* cbb = cb ? cb->get("bytes") : nullptr;
                    const uint64_t book = cbb ? cbb->u64() : 0;
                    const uint64_t df = file.range("dflash2").size();
                    if (df > 2 * book) in.dflash2_vram_bytes = df - 2 * book;
                }
            }
            const uint64_t reserve_mib = o.vram_reserve_given
                                             ? (uint64_t) std::max(o.vram_reserve_mib, 0)
                                             : (uint64_t) models::kQwen4A3bReserve.mib;
            in.vram_reserve_bytes = reserve_mib << 20;
        }
        return single_card_may_read_beside(in);
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::qwen4exp
