#include "models.h"

#include "../llama-ext.h"
#include "../llama-io.h"
#include "../llama-kv-cache.h"

#include <algorithm>
#include <limits>

void llama_model_mllama::load_arch_hparams(llama_model_loader & ml) {
    llama_model_llama::load_arch_hparams(ml);
    uint32_t n_cross;
    ml.get_arr_n(LLM_KV_ATTENTION_CROSS_ATTENTION_LAYERS, n_cross);
    if (!n_cross || n_cross >= hparams.n_layer()) {
        throw std::runtime_error("invalid number of Mllama cross-attention layers");
    }
    ml.get_arr(LLM_KV_ATTENTION_CROSS_ATTENTION_LAYERS, cross_layers);
    if (!std::is_sorted(cross_layers.begin(), cross_layers.end()) ||
        std::adjacent_find(cross_layers.begin(), cross_layers.end()) != cross_layers.end() ||
        cross_layers.front() == 0 || cross_layers.back() >= hparams.n_layer() - 1 ||
        !hparams.n_head_kv() || hparams.n_head() % hparams.n_head_kv() != 0 ||
        hparams.n_embd_head_k() != hparams.n_embd_head_v()) {
        throw std::runtime_error("invalid Mllama cross-attention configuration");
    }
    for (uint32_t il = 1; il < hparams.n_layer(); ++il) {
        if (hparams.n_head(il) != hparams.n_head() || hparams.n_head_kv(il) != hparams.n_head_kv()) {
            throw std::runtime_error("Mllama requires uniform attention head counts");
        }
    }
    type = hparams.n_layer() == 40 ? LLM_TYPE_11B : LLM_TYPE_UNKNOWN;
}

void llama_model_mllama::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    // The image token and seven reserved rows are input-only.
    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab + 8}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k * n_head}, 0);
        layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, n_embd_k_gqa}, 0);
        layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, n_embd_v_gqa}, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v * n_head, n_embd}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);

        if (std::binary_search(cross_layers.begin(), cross_layers.end(), i)) {
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);
            // Mobile checkpoints fold the two gates into the output projections.
            layer.attn_pass_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {1}, TENSOR_NOT_REQUIRED);
            layer.ffn_gate_inp   = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {1}, TENSOR_NOT_REQUIRED);
            if ((layer.attn_pass_gate == nullptr) != (layer.ffn_gate_inp == nullptr)) {
                throw std::runtime_error("incomplete Mllama cross-attention gates");
            }
        } else {
            layer.rope_freqs = create_tensor(tn(LLM_TENSOR_ROPE_FREQS, "weight", i), {n_rot/2}, TENSOR_NOT_REQUIRED | (i != 0 ? TENSOR_DUPLICATED : 0));
        }
    }
}

namespace {

constexpr uint32_t max_image_rows = 4*(40*40 + 1);

// Image K/V have a different length and lifetime from the causal text cache.
struct mllama_image {
    llama_pos pos;
    uint32_t n_rows;
    uint32_t n_valid;
    std::vector<float> projected;
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buf;
    std::vector<ggml_tensor *> keys;
    std::vector<ggml_tensor *> values;

    mllama_image(const llama_model_mllama & model, llama_pos pos, uint32_t n_rows, uint32_t n_valid) :
            pos(pos), n_rows(n_rows), n_valid(n_valid) {
        const auto & hp = model.hparams;
        ctx.reset(ggml_init({2*model.cross_layers.size()*ggml_tensor_overhead(), nullptr, true}));
        for (uint32_t il : model.cross_layers) {
            keys.push_back(ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, hp.n_embd_head_k(il), hp.n_head_kv(il), n_rows));
            values.push_back(ggml_dup_tensor(ctx.get(), keys.back()));
        }
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
        if (!buf) {
            throw std::bad_alloc();
        }
    }
};

using image_ptr = std::shared_ptr<mllama_image>;
using image_map = std::map<llama_seq_id, image_ptr>;

struct mllama_memory : llama_kv_cache {
    const llama_model_mllama & owner;
    image_map images;

    mllama_memory(const llama_model_mllama & model, const llama_memory_params & params, const llama_cparams & cp) :
        llama_kv_cache(model, params.no_alloc, model.hparams, params.type_k, params.type_v, !cp.flash_attn,
                cp.offload_kqv, cp.kv_unified, cp.n_ctx_seq, cp.n_seq_max, 0, LLAMA_SWA_TYPE_NONE, nullptr,
                [&](int il) { return !model.layers[il].attn_q_norm; }, nullptr, nullptr), owner(model) {}

    bool get_can_shift() const override { return false; }

    llama_memory_context_ptr init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) override {
        const auto & batch = balloc.get_batch();
        for (int32_t i = 0; i < batch.n_tokens && !images.empty(); ++i) {
            for (int32_t j = 1; j < batch.n_seq_id[i]; ++j) {
                auto a = images.find(batch.seq_id[i][0]);
                auto b = images.find(batch.seq_id[i][j]);
                if (a != b && (a == images.end() || b == images.end() || a->second != b->second)) {
                    LLAMA_LOG_ERROR("%s: cannot share tokens between sequences with different images\n", __func__);
                    return std::make_unique<llama_kv_cache_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
                }
            }
        }
        return llama_kv_cache::init_batch(balloc, n_ubatch, embd_all);
    }

    void clear(bool data) override {
        llama_kv_cache::clear(data);
        images.clear();
    }

    bool seq_rm(llama_seq_id id, llama_pos p0, llama_pos p1) override {
        if (!llama_kv_cache::seq_rm(id, p0, p1)) {
            return false;
        }
        for (auto it = images.begin(); it != images.end();) {
            const auto pos = it->second->pos;
            if ((id < 0 || it->first == id) && p0 <= pos && (p1 < 0 || pos < p1)) {
                it = images.erase(it);
            } else {
                ++it;
            }
        }
        return true;
    }

    void seq_cp(llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1) override {
        llama_kv_cache::seq_cp(src, dst, p0, p1);
        if (src == dst) {
            return;
        }
        auto it = images.find(src);
        if (it != images.end() && it->second->projected.empty() && p0 <= it->second->pos && (p1 < 0 || it->second->pos < p1)) {
            images[dst] = it->second;
        } else if (get_stream(src) != get_stream(dst) || (p0 <= 0 && p1 < 0)) {
            images.erase(dst);
        }
    }

    void seq_keep(llama_seq_id id) override {
        llama_kv_cache::seq_keep(id);
        auto it = images.find(id);
        images = it == images.end() ? image_map{} : image_map{*it};
    }

    void state_write(llama_io_write_i & io, llama_seq_id id, llama_state_seq_flags flags) const override {
        llama_kv_cache::state_write(io, id, flags);
        if (io.layout_only() || (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
            return;
        }
        const uint32_t count = id < 0 ? images.size() : images.count(id);
        io.write(&count, sizeof(count));
        for (const auto & [seq, img] : images) {
            if (id >= 0 && id != seq) {
                continue;
            }
            if (!img->projected.empty() || img->pos > seq_pos_max(seq)) {
                throw std::runtime_error("cannot save an unprocessed image");
            }
            io.write(&seq, sizeof(seq));
            io.write(&img->pos, sizeof(img->pos));
            io.write(&img->n_rows, sizeof(img->n_rows));
            io.write(&img->n_valid, sizeof(img->n_valid));
            for (size_t i = 0; i < img->keys.size(); ++i) {
                io.write_tensor(img->keys[i],   0, ggml_nbytes(img->keys[i]));
                io.write_tensor(img->values[i], 0, ggml_nbytes(img->values[i]));
            }
        }
    }

    void state_read(llama_io_read_i & io, llama_seq_id id, llama_state_seq_flags flags) override {
        llama_kv_cache::state_read(io, id, flags);
        if (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) {
            return;
        }
        try {
            read_images(io, id);
        } catch (const std::runtime_error &) {
            state_clear(id);
            throw;
        }
    }

    void read_images(llama_io_read_i & io, llama_seq_id id) {
        uint32_t count;
        io.read(&count, sizeof(count));
        if (count > (id < 0 ? get_n_seq_max() : 1)) {
            throw std::runtime_error("invalid number of image caches");
        }
        if (id < 0) {
            images.clear();
        } else {
            images.erase(id);
        }
        for (uint32_t j = 0; j < count; ++j) {
            llama_seq_id seq;
            llama_pos pos;
            uint32_t rows, valid;
            io.read(&seq, sizeof(seq));
            io.read(&pos, sizeof(pos));
            io.read(&rows, sizeof(rows));
            io.read(&valid, sizeof(valid));
            seq = id < 0 ? seq : id;
            if (seq < 0 || (uint32_t) seq >= get_n_seq_max() || images.count(seq) ||
                    pos < 0 || pos > seq_pos_max(seq) || rows > max_image_rows || !valid || valid > rows) {
                throw std::runtime_error("invalid image cache");
            }
            auto img = std::make_shared<mllama_image>(owner, pos, rows, valid);
            for (size_t i = 0; i < img->keys.size(); ++i) {
                io.read_tensor(img->keys[i],   0, ggml_nbytes(img->keys[i]));
                io.read_tensor(img->values[i], 0, ggml_nbytes(img->values[i]));
            }
            images[seq] = img;
        }
    }
};

struct mllama_input : llm_graph_input_i {
    struct stream {
        image_ptr img;
        int64_t n_tokens = 0;
        ggml_tensor * input = nullptr;
        ggml_tensor * rows  = nullptr;
        ggml_tensor * mask  = nullptr;
        ggml_tensor * kq_mask = nullptr;

        bool operator==(const stream & other) const {
            return img == other.img && n_tokens == other.n_tokens;
        }
    };

    std::map<llama_seq_id, stream> streams;
    ggml_tensor * mlp = nullptr;

    static std::map<llama_seq_id, stream> select(const llm_graph_params & params) {
        const auto * kv = static_cast<const llama_kv_cache_context *>(params.mctx)->get_kv();
        const auto & cache = static_cast<const mllama_memory *>(kv)->images;
        const auto & ubatch = params.ubatch;
        std::map<llama_seq_id, stream> result;
        for (uint32_t i = 0; i < ubatch.n_tokens && !cache.empty(); ++i) {
            if (!ubatch.n_seq_id[i]) {
                continue;
            }
            auto it = cache.find(ubatch.seq_id[i][0]);
            if (it != cache.end()) {
                auto & s = result[it->first];
                s.img = it->second;
                ++s.n_tokens;
            }
        }
        return result;
    }

    bool can_reuse(const llm_graph_params & params) override {
        for (const auto & [seq, s] : streams) {
            if (s.input) {
                return false;
            }
        }
        return streams == select(params);
    }

    void set_input(const llama_ubatch * ubatch) override {
        if (streams.empty()) {
            return;
        }
        auto * mlp_data = (float *) mlp->data;
        std::fill_n(mlp_data, ubatch->n_tokens, 0.0f);
        for (const auto & [seq, s] : streams) {
            auto & img = *s.img;
            if (s.input) {
                ggml_backend_tensor_set(s.input, img.projected.data(), 0, ggml_nbytes(s.input));
                std::vector<float>().swap(img.projected);
            }
            auto * mask = (float *) s.mask->data;
            auto * rows = s.rows ? (int32_t *) s.rows->data : nullptr;
            for (uint32_t t = 0; t < ubatch->n_tokens; ++t) {
                if (ubatch->seq_id[t][0] != seq) {
                    continue;
                }
                if (rows) {
                    *rows++ = t;
                }
                // Fully masked HF prefix rows attend to all tiles, but skip the cross MLP.
                mlp_data[t] = ubatch->pos[t] >= img.pos;
                const uint32_t n = mlp_data[t] ? img.n_valid : img.n_rows;
                std::fill_n(mask, n, 0.0f);
                std::fill(mask + n, mask + img.n_rows, -std::numeric_limits<float>::infinity());
                mask += img.n_rows;
            }
        }
    }
};

} // namespace

bool llama_set_cross_attention(llama_context * ctx, llama_seq_id seq_id, llama_pos image_pos, llama_embd image, size_t n_valid) {
    if (!ctx || !llama_get_memory(ctx)) {
        return false;
    }
    const auto * model = llama_get_model(ctx);
    if (model->arch != LLM_ARCH_MLLAMA || seq_id < 0 || (uint32_t) seq_id >= llama_n_seq_max(ctx) ||
            image_pos < 0 || !image.data || image.n_embd != model->hparams.n_embd ||
            image.n_rows > max_image_rows || !n_valid || n_valid > image.n_rows) {
        return false;
    }
    auto * mem = static_cast<mllama_memory *>(llama_get_memory(ctx));
    try {
        auto img = std::make_shared<mllama_image>(mem->owner, image_pos, image.n_rows, n_valid);
        img->projected.assign(image.data, image.data + image.n_rows*image.n_embd);
        mem->images[seq_id] = img;
    } catch (const std::bad_alloc &) {
        return false;
    }
    return true;
}

llama_memory_i * llama_model_mllama::create_memory(const llama_memory_params & params, const llama_cparams & cp) const {
    return new mllama_memory(*this, params, cp);
}

std::unique_ptr<llm_graph_context> llama_model_mllama::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_mllama::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t d = hparams.n_embd_head_k();
    const float scale = 1.0f/sqrtf(float(d));

    auto * cur = build_inp_embd(model.tok_embd);
    auto * pos = build_inp_pos();
    auto * ids = build_inp_out_ids();
    auto * self = build_attn_inp_kv();
    auto * image = static_cast<mllama_input *>(res->add_input(std::make_unique<mllama_input>()));
    image->streams = mllama_input::select(params);
    if (!image->streams.empty()) {
        image->mlp = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_tokens);
        ggml_set_input(image->mlp);
        for (auto & [seq, s] : image->streams) {
            if (!s.img->projected.empty()) {
                s.input = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, s.img->n_rows);
                ggml_set_input(s.input);
            }
            if (s.n_tokens != n_tokens) {
                s.rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, s.n_tokens);
                ggml_set_input(s.rows);
            }
            s.mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, s.img->n_rows, s.n_tokens);
            ggml_set_input(s.mask);
            s.kq_mask = cparams.flash_attn ? ggml_cast(ctx0, s.mask, GGML_TYPE_F16) : s.mask;
        }
    }

    size_t ic = 0;
    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        const bool is_cross = layer.attn_q_norm != nullptr;
        res->t_layer_inp[il] = cur;
        if (is_cross && image->streams.empty()) {
            continue;
        }
        auto * residual = cur;
        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        if (is_cross) {
            auto * q = ggml_reshape_3d(ctx0, build_lora_mm(layer.wq, cur), d, n_head, n_tokens);
            q = build_norm(q, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
            cur = nullptr;
            for (const auto & [seq, s] : image->streams) {
                auto * k = s.img->keys[ic];
                auto * v = s.img->values[ic];
                if (s.input) {
                    auto * key = ggml_reshape_3d(ctx0, build_lora_mm(layer.wk, s.input), d, n_head_kv, s.img->n_rows);
                    key = build_norm(key, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
                    auto * value = ggml_reshape_3d(ctx0, build_lora_mm(layer.wv, s.input), d, n_head_kv, s.img->n_rows);
                    cb(key,   "cross_k", il);
                    cb(value, "cross_v", il);
                    k = ggml_cpy(ctx0, key, k);
                    v = ggml_cpy(ctx0, value, v);
                }
                // Gather only this sequence's queries instead of concatenating image caches.
                auto * query = q;
                if (s.rows) {
                    query = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, q, d*n_head, n_tokens), s.rows);
                    query = ggml_reshape_3d(ctx0, query, d, n_head, s.n_tokens);
                    if (!cur) {
                        cur = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, d*n_head, n_tokens), 0.0f);
                    }
                }
                auto * out = build_attn_mha(query, k, v, s.kq_mask, nullptr, nullptr, nullptr, nullptr, nullptr, 0, scale, il);
                cur = s.rows ? ggml_set_rows(ctx0, cur, out, s.rows) : out;
            }
            ++ic;
            cur = build_lora_mm(layer.wo, cur);
            if (layer.attn_pass_gate) {
                cur = ggml_mul(ctx0, cur, layer.attn_pass_gate);
            }
        } else {
            auto [q, k, v] = build_qkv(layer, cur, d, n_head, n_head_kv, il);
            q = build_rope(q, pos, il);
            k = build_rope(k, pos, il);
            cur = build_attn(self, layer.wo, nullptr, q, k, v, nullptr, nullptr, nullptr, scale, il);
        }
        cb(cur, "attn_out", il);
        if (il == n_layer - 1 && ids) {
            cur = ggml_get_rows(ctx0, cur, ids);
            residual = ggml_get_rows(ctx0, residual, ids);
        }
        residual = ggml_add(ctx0, residual, cur);
        cur = build_norm(residual, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cur = build_ffn(cur, layer.ffn_up, nullptr, layer.ffn_gate, nullptr, layer.ffn_down, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        if (is_cross) {
            if (layer.ffn_gate_inp) {
                cur = ggml_mul(ctx0, cur, layer.ffn_gate_inp);
            }
            cur = ggml_mul(ctx0, cur, image->mlp);
        }
        cur = build_cvec(ggml_add(ctx0, residual, cur), il);
        cb(cur, "l_out", il);
    }
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;
    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
