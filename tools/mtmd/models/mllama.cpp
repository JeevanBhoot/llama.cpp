#include "models.h"

ggml_cgraph * mtmd_graph_mllama::build() {
    const int n_tiles = hparams.preproc_max_tiles;
    const int n_pos = n_patches / n_tiles + 1;
    const int stride = n_tiles == 1 ? n_pos : GGML_PAD(n_pos, tile_alignment);
    const int n_tokens = stride * n_tiles;

    // The tiles are stacked vertically, so im2col keeps their patches in tile order.
    ggml_tensor * kernel = ggml_reshape_4d(ctx0, model.patch_embeddings_0, patch_size, patch_size, 3, n_embd);
    ggml_tensor * cur = ggml_im2col(ctx0, kernel, build_inp_raw(), patch_size, patch_size, 0, 0, 1, 1, true, GGML_TYPE_F32);
    cur = build_mm(model.patch_embeddings_0, cur);
    cur = ggml_reshape_3d(ctx0, cur, n_embd, n_pos - 1, n_tiles);
    cb(cur, "patch_conv", -1);

    ggml_tensor * mask = nullptr;
    ggml_tensor * post = model.tile_post;
    if (n_tiles == 1) {
        // Mobile uses the first tile of the first aspect ratio. Its position tables include the gates.
        auto first_tile = [&](ggml_tensor * t, int rows) {
            ggml_tensor * tile = ggml_view_2d(ctx0, t, n_embd, rows, t->nb[1], 0);
            return ggml_cast(ctx0, tile, GGML_TYPE_F32);
        };
        cur = ggml_add(ctx0, cur, first_tile(model.position_embeddings, n_pos - 1));
        cur = ggml_concat(ctx0, first_tile(model.class_embedding, 1), cur, 1);
        post = first_tile(model.tile_post, 1);
    } else {
        ggml_tensor * id = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
        ggml_set_name(id, "aspect_ratio_id");
        ggml_set_input(id);

        auto tile_embd = [&](ggml_tensor * w, ggml_tensor * scale, int n) {
            ggml_tensor * t = ggml_get_rows(ctx0, w, id);
            t = ggml_mul(ctx0, t, scale);
            return ggml_reshape_3d(ctx0, t, n_embd, n, n_tiles);
        };
        cur = ggml_add(ctx0, cur, tile_embd(model.tile_pre, model.tile_pre_scale, 1));
        ggml_tensor * cls = ggml_repeat_4d(ctx0, model.class_embedding, n_embd, 1, n_tiles, 1);
        cur = ggml_concat(ctx0, cls, cur, 1);
        cur = ggml_add(ctx0, cur, model.position_embeddings);
        cur = ggml_add(ctx0, cur, tile_embd(model.tile_pos_embd, model.tile_pos_scale, n_pos));
        post = tile_embd(post, model.tile_post_scale, 1);
        mask = build_inp_attn_mask(n_tokens, n_tokens);
    }

    cur = build_norm(cur, model.pre_ln_w, model.pre_ln_b, NORM_TYPE_NORMAL, eps, -1);
    cb(cur, "pre_ln", -1);
    if (stride != n_pos) {
        cur = ggml_pad(ctx0, cur, 0, stride - n_pos, 0, 0);
    }
    cur = ggml_reshape_2d(ctx0, cur, n_embd, n_tokens);

    ggml_tensor * features = nullptr;
    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        // Projection columns follow the selected layer inputs, then the final global output.
        if (hparams.is_feature_layer(il)) {
            features = features ? ggml_concat(ctx0, features, cur, 0) : cur;
        }
        if (il == n_layer - hparams.n_global_layers) {
            cur = build_norm(cur, model.post_ln_w, model.post_ln_b, NORM_TYPE_NORMAL, eps, -1);
            cur = ggml_reshape_3d(ctx0, cur, n_embd, stride, n_tiles);
            cur = ggml_add(ctx0, cur, post);
            cur = ggml_reshape_2d(ctx0, cur, n_embd, n_tokens);
            cb(cur, "global_inp", -1);
        }

        ggml_tensor * norm = build_norm(cur, layer.ln_1_w, layer.ln_1_b, NORM_TYPE_NORMAL, eps, il);
        ggml_tensor * q = ggml_reshape_3d(ctx0, build_mm(layer.q_w, norm), d_head, n_head, n_tokens);
        ggml_tensor * k = ggml_reshape_3d(ctx0, build_mm(layer.k_w, norm), d_head, n_head, n_tokens);
        ggml_tensor * v = ggml_reshape_3d(ctx0, build_mm(layer.v_w, norm), d_head, n_head, n_tokens);
        ggml_tensor * attn = build_attn(layer.o_w, nullptr, q, k, v, mask, kq_scale, il);
        if (layer.ls_1_w) {
            attn = ggml_mul(ctx0, attn, layer.ls_1_w);
        }
        cur = ggml_add(ctx0, cur, attn);

        norm = build_norm(cur, layer.ln_2_w, layer.ln_2_b, NORM_TYPE_NORMAL, eps, il);
        ggml_tensor * ffn = build_ffn(norm, layer.ff_up_w, layer.ff_up_b, nullptr, nullptr,
                                      layer.ff_down_w, layer.ff_down_b, hparams.ffn_op, il);
        if (layer.ls_2_w) {
            ffn = ggml_mul(ctx0, ffn, layer.ls_2_w);
        }
        cur = ggml_add(ctx0, cur, ffn);
        cb(cur, "layer_out", il);
    }

    cur = ggml_concat(ctx0, features, cur, 0);
    if (stride != n_pos) {
        cur = ggml_view_3d(ctx0, cur, cur->ne[0], n_pos, n_tiles, cur->nb[1], stride * cur->nb[1], 0);
        cur = ggml_cont_2d(ctx0, cur, cur->ne[0], n_tiles * n_pos);
    }
    cur = build_mm(model.mm_0_w, cur);
    cur = ggml_add(ctx0, cur, model.mm_0_b);
    cb(cur, "projected", -1);
    ggml_build_forward_expand(gf, cur);
    return gf;
}
