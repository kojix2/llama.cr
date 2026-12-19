require "file/tempfile"
require "../src/llama/lib_llama"

C_PROBE = <<-'C'
  #include <stddef.h>
  #include <stdio.h>
  #include "llama.h"

  #define PRINT_SIZE(type) printf(#type ".sizeof=%zu\n", sizeof(struct type))
  #define PRINT_OFFSET(type, field) printf(#type "." #field "=%zu\n", offsetof(struct type, field))
  #define PRINT_FIELD_SIZE(type, field) printf(#type "." #field ".sizeof=%zu\n", sizeof(((struct type *) 0)->field))

  int main(void) {
      PRINT_SIZE(llama_model_imatrix_data);
      PRINT_OFFSET(llama_model_imatrix_data, name);
      PRINT_OFFSET(llama_model_imatrix_data, data);
      PRINT_OFFSET(llama_model_imatrix_data, size);

      PRINT_SIZE(llama_model_quantize_params);
      PRINT_OFFSET(llama_model_quantize_params, nthread);
      PRINT_OFFSET(llama_model_quantize_params, ftype);
      PRINT_OFFSET(llama_model_quantize_params, output_tensor_type);
      PRINT_OFFSET(llama_model_quantize_params, token_embedding_type);
      PRINT_OFFSET(llama_model_quantize_params, allow_requantize);
      PRINT_OFFSET(llama_model_quantize_params, quantize_output_tensor);
      PRINT_OFFSET(llama_model_quantize_params, only_copy);
      PRINT_OFFSET(llama_model_quantize_params, pure);
      PRINT_OFFSET(llama_model_quantize_params, keep_split);
      PRINT_OFFSET(llama_model_quantize_params, dry_run);
      PRINT_OFFSET(llama_model_quantize_params, imatrix);
      PRINT_OFFSET(llama_model_quantize_params, kv_overrides);
      PRINT_OFFSET(llama_model_quantize_params, tt_overrides);
      PRINT_OFFSET(llama_model_quantize_params, prune_layers);
      PRINT_OFFSET(llama_model_quantize_params, max_buf_size);
      PRINT_OFFSET(llama_model_quantize_params, activations);
      PRINT_OFFSET(llama_model_quantize_params, statistics);
      PRINT_OFFSET(llama_model_quantize_params, stats_schema);
      PRINT_OFFSET(llama_model_quantize_params, target_bpw);
      PRINT_FIELD_SIZE(llama_model_quantize_params, target_bpw);
      PRINT_OFFSET(llama_model_quantize_params, target_size);
      PRINT_FIELD_SIZE(llama_model_quantize_params, target_size);
      PRINT_OFFSET(llama_model_quantize_params, state_file);
      PRINT_OFFSET(llama_model_quantize_params, target_exclude);
      PRINT_OFFSET(llama_model_quantize_params, abort_callback);
      PRINT_OFFSET(llama_model_quantize_params, abort_callback_data);

      PRINT_SIZE(llama_model_params);
      PRINT_OFFSET(llama_model_params, devices);
      PRINT_OFFSET(llama_model_params, tensor_buft_overrides);
      PRINT_OFFSET(llama_model_params, n_gpu_layers);
      PRINT_OFFSET(llama_model_params, split_mode);
      PRINT_OFFSET(llama_model_params, load_mode);
      PRINT_OFFSET(llama_model_params, lazy_mode);
      PRINT_OFFSET(llama_model_params, main_gpu);
      PRINT_OFFSET(llama_model_params, tensor_split);
      PRINT_OFFSET(llama_model_params, progress_callback);
      PRINT_OFFSET(llama_model_params, progress_callback_user_data);
      PRINT_OFFSET(llama_model_params, kv_overrides);
      PRINT_OFFSET(llama_model_params, vocab_only);
      PRINT_OFFSET(llama_model_params, check_tensors);
      PRINT_OFFSET(llama_model_params, use_extra_bufts);
      PRINT_OFFSET(llama_model_params, no_host);
      PRINT_OFFSET(llama_model_params, no_alloc);
      PRINT_OFFSET(llama_model_params, load_mtp);

      PRINT_SIZE(llama_context_params);
      PRINT_OFFSET(llama_context_params, n_ctx);
      PRINT_OFFSET(llama_context_params, n_batch);
      PRINT_OFFSET(llama_context_params, n_ubatch);
      PRINT_OFFSET(llama_context_params, n_seq_max);
      PRINT_OFFSET(llama_context_params, n_rs_seq);
      PRINT_OFFSET(llama_context_params, n_outputs_max);
      PRINT_OFFSET(llama_context_params, n_outputs_max_per_seq);
      PRINT_OFFSET(llama_context_params, n_threads);
      PRINT_OFFSET(llama_context_params, n_threads_batch);
      PRINT_OFFSET(llama_context_params, ctx_type);
      PRINT_OFFSET(llama_context_params, rope_scaling_type);
      PRINT_OFFSET(llama_context_params, pooling_type);
      PRINT_OFFSET(llama_context_params, attention_type);
      PRINT_OFFSET(llama_context_params, flash_attn_type);
      PRINT_OFFSET(llama_context_params, rope_freq_base);
      PRINT_OFFSET(llama_context_params, rope_freq_scale);
      PRINT_OFFSET(llama_context_params, yarn_ext_factor);
      PRINT_OFFSET(llama_context_params, yarn_attn_factor);
      PRINT_OFFSET(llama_context_params, yarn_beta_fast);
      PRINT_OFFSET(llama_context_params, yarn_beta_slow);
      PRINT_OFFSET(llama_context_params, yarn_orig_ctx);
      PRINT_OFFSET(llama_context_params, cb_eval);
      PRINT_OFFSET(llama_context_params, cb_eval_user_data);
      PRINT_OFFSET(llama_context_params, type_k);
      PRINT_OFFSET(llama_context_params, type_v);
      PRINT_OFFSET(llama_context_params, moe_cache_size);
      PRINT_FIELD_SIZE(llama_context_params, moe_cache_size);
      PRINT_OFFSET(llama_context_params, moe_cache_cpu_share);
      PRINT_FIELD_SIZE(llama_context_params, moe_cache_cpu_share);
      PRINT_OFFSET(llama_context_params, abort_callback);
      PRINT_OFFSET(llama_context_params, abort_callback_data);
      PRINT_OFFSET(llama_context_params, embeddings);
      PRINT_OFFSET(llama_context_params, offload_kqv);
      PRINT_OFFSET(llama_context_params, no_perf);
      PRINT_OFFSET(llama_context_params, op_offload);
      PRINT_OFFSET(llama_context_params, swa_full);
      PRINT_OFFSET(llama_context_params, kv_unified);
      PRINT_OFFSET(llama_context_params, samplers);
      PRINT_OFFSET(llama_context_params, n_samplers);
      PRINT_OFFSET(llama_context_params, ctx_other);
      PRINT_SIZE(llama_batch);
      PRINT_OFFSET(llama_batch, n_tokens);
      PRINT_OFFSET(llama_batch, token);
      PRINT_OFFSET(llama_batch, embd);
      PRINT_OFFSET(llama_batch, pos);
      PRINT_OFFSET(llama_batch, n_seq_id);
      PRINT_OFFSET(llama_batch, seq_id);
      PRINT_OFFSET(llama_batch, logits);
      PRINT_SIZE(llama_embd);
      PRINT_OFFSET(llama_embd, data);
      PRINT_OFFSET(llama_embd, n_rows);
      PRINT_OFFSET(llama_embd, n_embd);
      PRINT_SIZE(llama_perf_context_data);
      PRINT_OFFSET(llama_perf_context_data, t_start_ms);
      PRINT_OFFSET(llama_perf_context_data, t_load_ms);
      PRINT_OFFSET(llama_perf_context_data, t_p_eval_ms);
      PRINT_OFFSET(llama_perf_context_data, t_eval_ms);
      PRINT_OFFSET(llama_perf_context_data, n_p_eval);
      PRINT_OFFSET(llama_perf_context_data, n_eval);
      PRINT_OFFSET(llama_perf_context_data, n_reused);
      PRINT_OFFSET(llama_perf_context_data, n_reallocs_same);
      PRINT_OFFSET(llama_perf_context_data, n_reallocs_diff);
      PRINT_SIZE(llama_model_tensor_buft_override);
      PRINT_OFFSET(llama_model_tensor_buft_override, pattern);
      PRINT_OFFSET(llama_model_tensor_buft_override, buft);
      PRINT_FIELD_SIZE(llama_model_tensor_buft_override, buft);

      PRINT_SIZE(llama_opt_params);
      PRINT_OFFSET(llama_opt_params, n_ctx_train);
      PRINT_OFFSET(llama_opt_params, param_filter);
      PRINT_OFFSET(llama_opt_params, param_filter_ud);
      PRINT_OFFSET(llama_opt_params, get_opt_pars);
      PRINT_OFFSET(llama_opt_params, get_opt_pars_ud);
      PRINT_OFFSET(llama_opt_params, optimizer_type);
      PRINT_SIZE(ggml_opt_optimizer_params);
      PRINT_OFFSET(ggml_opt_optimizer_params, adamw);
      PRINT_OFFSET(ggml_opt_optimizer_params, adamw.alpha);
      PRINT_OFFSET(ggml_opt_optimizer_params, adamw.beta1);
      PRINT_OFFSET(ggml_opt_optimizer_params, adamw.beta2);
      PRINT_OFFSET(ggml_opt_optimizer_params, adamw.eps);
      PRINT_OFFSET(ggml_opt_optimizer_params, adamw.wd);
      PRINT_OFFSET(ggml_opt_optimizer_params, sgd);
      PRINT_OFFSET(ggml_opt_optimizer_params, sgd.alpha);
      PRINT_OFFSET(ggml_opt_optimizer_params, sgd.wd);
      return 0;
  }
  C

def crystal_layout : Hash(String, Int32)
  {
    "llama_model_imatrix_data.sizeof"                    => sizeof(Llama::LibLlama::LlamaModelImatrixData),
    "llama_model_imatrix_data.name"                      => offsetof(Llama::LibLlama::LlamaModelImatrixData, @name),
    "llama_model_imatrix_data.data"                      => offsetof(Llama::LibLlama::LlamaModelImatrixData, @data),
    "llama_model_imatrix_data.size"                      => offsetof(Llama::LibLlama::LlamaModelImatrixData, @size),
    "llama_model_quantize_params.sizeof"                 => sizeof(Llama::LibLlama::LlamaModelQuantizeParams),
    "llama_model_quantize_params.nthread"                => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @nthread),
    "llama_model_quantize_params.ftype"                  => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @ftype),
    "llama_model_quantize_params.output_tensor_type"     => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @output_tensor_type),
    "llama_model_quantize_params.token_embedding_type"   => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @token_embedding_type),
    "llama_model_quantize_params.allow_requantize"       => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @allow_requantize),
    "llama_model_quantize_params.quantize_output_tensor" => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @quantize_output_tensor),
    "llama_model_quantize_params.only_copy"              => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @only_copy),
    "llama_model_quantize_params.pure"                   => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @pure),
    "llama_model_quantize_params.keep_split"             => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @keep_split),
    "llama_model_quantize_params.dry_run"                => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @dry_run),
    "llama_model_quantize_params.imatrix"                => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @imatrix),
    "llama_model_quantize_params.kv_overrides"           => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @kv_overrides),
    "llama_model_quantize_params.tt_overrides"           => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @tensor_types),
    "llama_model_quantize_params.prune_layers"           => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @prune_layers),
    "llama_model_quantize_params.max_buf_size"           => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @max_buf_size),
    "llama_model_quantize_params.activations"            => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @activations),
    "llama_model_quantize_params.statistics"             => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @statistics),
    "llama_model_quantize_params.stats_schema"           => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @stats_schema),
    "llama_model_quantize_params.target_bpw"             => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @target_bpw),
    "llama_model_quantize_params.target_bpw.sizeof"      => sizeof(typeof(Llama::LibLlama::LlamaModelQuantizeParams.new.target_bpw)),
    "llama_model_quantize_params.target_size"            => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @target_size),
    "llama_model_quantize_params.target_size.sizeof"     => sizeof(typeof(Llama::LibLlama::LlamaModelQuantizeParams.new.target_size)),
    "llama_model_quantize_params.state_file"             => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @state_file),
    "llama_model_quantize_params.target_exclude"         => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @target_exclude),
    "llama_model_quantize_params.abort_callback"         => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @abort_callback),
    "llama_model_quantize_params.abort_callback_data"    => offsetof(Llama::LibLlama::LlamaModelQuantizeParams, @abort_callback_data),
    "llama_model_params.sizeof"                          => sizeof(Llama::LibLlama::LlamaModelParams),
    "llama_model_params.devices"                         => offsetof(Llama::LibLlama::LlamaModelParams, @devices),
    "llama_model_params.tensor_buft_overrides"           => offsetof(Llama::LibLlama::LlamaModelParams, @tensor_buft_overrides),
    "llama_model_params.n_gpu_layers"                    => offsetof(Llama::LibLlama::LlamaModelParams, @n_gpu_layers),
    "llama_model_params.split_mode"                      => offsetof(Llama::LibLlama::LlamaModelParams, @split_mode),
    "llama_model_params.load_mode"                       => offsetof(Llama::LibLlama::LlamaModelParams, @load_mode),
    "llama_model_params.lazy_mode"                       => offsetof(Llama::LibLlama::LlamaModelParams, @lazy_mode),
    "llama_model_params.main_gpu"                        => offsetof(Llama::LibLlama::LlamaModelParams, @main_gpu),
    "llama_model_params.tensor_split"                    => offsetof(Llama::LibLlama::LlamaModelParams, @tensor_split),
    "llama_model_params.progress_callback"               => offsetof(Llama::LibLlama::LlamaModelParams, @progress_callback),
    "llama_model_params.progress_callback_user_data"     => offsetof(Llama::LibLlama::LlamaModelParams, @progress_callback_user_data),
    "llama_model_params.kv_overrides"                    => offsetof(Llama::LibLlama::LlamaModelParams, @kv_overrides),
    "llama_model_params.vocab_only"                      => offsetof(Llama::LibLlama::LlamaModelParams, @vocab_only),
    "llama_model_params.check_tensors"                   => offsetof(Llama::LibLlama::LlamaModelParams, @check_tensors),
    "llama_model_params.use_extra_bufts"                 => offsetof(Llama::LibLlama::LlamaModelParams, @use_extra_bufts),
    "llama_model_params.no_host"                         => offsetof(Llama::LibLlama::LlamaModelParams, @no_host),
    "llama_model_params.no_alloc"                        => offsetof(Llama::LibLlama::LlamaModelParams, @no_alloc),
    "llama_model_params.load_mtp"                        => offsetof(Llama::LibLlama::LlamaModelParams, @load_mtp),
    "llama_context_params.sizeof"                        => sizeof(Llama::LibLlama::LlamaContextParams),
    "llama_context_params.n_ctx"                         => offsetof(Llama::LibLlama::LlamaContextParams, @n_ctx),
    "llama_context_params.n_batch"                       => offsetof(Llama::LibLlama::LlamaContextParams, @n_batch),
    "llama_context_params.n_ubatch"                      => offsetof(Llama::LibLlama::LlamaContextParams, @n_ubatch),
    "llama_context_params.n_seq_max"                     => offsetof(Llama::LibLlama::LlamaContextParams, @n_seq_max),
    "llama_context_params.n_rs_seq"                      => offsetof(Llama::LibLlama::LlamaContextParams, @n_rs_seq),
    "llama_context_params.n_outputs_max"                 => offsetof(Llama::LibLlama::LlamaContextParams, @n_outputs_max),
    "llama_context_params.n_outputs_max_per_seq"         => offsetof(Llama::LibLlama::LlamaContextParams, @n_outputs_max_per_seq),
    "llama_context_params.n_threads"                     => offsetof(Llama::LibLlama::LlamaContextParams, @n_threads),
    "llama_context_params.n_threads_batch"               => offsetof(Llama::LibLlama::LlamaContextParams, @n_threads_batch),
    "llama_context_params.ctx_type"                      => offsetof(Llama::LibLlama::LlamaContextParams, @ctx_type),
    "llama_context_params.rope_scaling_type"             => offsetof(Llama::LibLlama::LlamaContextParams, @rope_scaling_type),
    "llama_context_params.pooling_type"                  => offsetof(Llama::LibLlama::LlamaContextParams, @pooling_type),
    "llama_context_params.attention_type"                => offsetof(Llama::LibLlama::LlamaContextParams, @attention_type),
    "llama_context_params.flash_attn_type"               => offsetof(Llama::LibLlama::LlamaContextParams, @flash_attn_type),
    "llama_context_params.rope_freq_base"                => offsetof(Llama::LibLlama::LlamaContextParams, @rope_freq_base),
    "llama_context_params.rope_freq_scale"               => offsetof(Llama::LibLlama::LlamaContextParams, @rope_freq_scale),
    "llama_context_params.yarn_ext_factor"               => offsetof(Llama::LibLlama::LlamaContextParams, @yarn_ext_factor),
    "llama_context_params.yarn_attn_factor"              => offsetof(Llama::LibLlama::LlamaContextParams, @yarn_attn_factor),
    "llama_context_params.yarn_beta_fast"                => offsetof(Llama::LibLlama::LlamaContextParams, @yarn_beta_fast),
    "llama_context_params.yarn_beta_slow"                => offsetof(Llama::LibLlama::LlamaContextParams, @yarn_beta_slow),
    "llama_context_params.yarn_orig_ctx"                 => offsetof(Llama::LibLlama::LlamaContextParams, @yarn_orig_ctx),
    "llama_context_params.cb_eval"                       => offsetof(Llama::LibLlama::LlamaContextParams, @cb_eval),
    "llama_context_params.cb_eval_user_data"             => offsetof(Llama::LibLlama::LlamaContextParams, @cb_eval_user_data),
    "llama_context_params.type_k"                        => offsetof(Llama::LibLlama::LlamaContextParams, @type_k),
    "llama_context_params.type_v"                        => offsetof(Llama::LibLlama::LlamaContextParams, @type_v),
    "llama_context_params.moe_cache_size"                => offsetof(Llama::LibLlama::LlamaContextParams, @moe_cache_size),
    "llama_context_params.moe_cache_size.sizeof"         => sizeof(typeof(Llama::LibLlama::LlamaContextParams.new.moe_cache_size)),
    "llama_context_params.moe_cache_cpu_share"           => offsetof(Llama::LibLlama::LlamaContextParams, @moe_cache_cpu_share),
    "llama_context_params.moe_cache_cpu_share.sizeof"    => sizeof(typeof(Llama::LibLlama::LlamaContextParams.new.moe_cache_cpu_share)),
    "llama_context_params.abort_callback"                => offsetof(Llama::LibLlama::LlamaContextParams, @abort_callback),
    "llama_context_params.abort_callback_data"           => offsetof(Llama::LibLlama::LlamaContextParams, @abort_callback_data),
    "llama_context_params.embeddings"                    => offsetof(Llama::LibLlama::LlamaContextParams, @embeddings),
    "llama_context_params.offload_kqv"                   => offsetof(Llama::LibLlama::LlamaContextParams, @offload_kqv),
    "llama_context_params.no_perf"                       => offsetof(Llama::LibLlama::LlamaContextParams, @no_perf),
    "llama_context_params.op_offload"                    => offsetof(Llama::LibLlama::LlamaContextParams, @op_offload),
    "llama_context_params.swa_full"                      => offsetof(Llama::LibLlama::LlamaContextParams, @swa_full),
    "llama_context_params.kv_unified"                    => offsetof(Llama::LibLlama::LlamaContextParams, @kv_unified),
    "llama_context_params.samplers"                      => offsetof(Llama::LibLlama::LlamaContextParams, @samplers),
    "llama_context_params.n_samplers"                    => offsetof(Llama::LibLlama::LlamaContextParams, @n_samplers),
    "llama_context_params.ctx_other"                     => offsetof(Llama::LibLlama::LlamaContextParams, @ctx_other),
    "llama_batch.sizeof"                                 => sizeof(Llama::LibLlama::LlamaBatch),
    "llama_batch.n_tokens"                               => offsetof(Llama::LibLlama::LlamaBatch, @n_tokens),
    "llama_batch.token"                                  => offsetof(Llama::LibLlama::LlamaBatch, @token),
    "llama_batch.embd"                                   => offsetof(Llama::LibLlama::LlamaBatch, @embd),
    "llama_batch.pos"                                    => offsetof(Llama::LibLlama::LlamaBatch, @pos),
    "llama_batch.n_seq_id"                               => offsetof(Llama::LibLlama::LlamaBatch, @n_seq_id),
    "llama_batch.seq_id"                                 => offsetof(Llama::LibLlama::LlamaBatch, @seq_id),
    "llama_batch.logits"                                 => offsetof(Llama::LibLlama::LlamaBatch, @logits),
    "llama_embd.sizeof"                                  => sizeof(Llama::LibLlama::LlamaEmbd),
    "llama_embd.data"                                    => offsetof(Llama::LibLlama::LlamaEmbd, @data),
    "llama_embd.n_rows"                                  => offsetof(Llama::LibLlama::LlamaEmbd, @n_rows),
    "llama_embd.n_embd"                                  => offsetof(Llama::LibLlama::LlamaEmbd, @n_embd),
    "llama_perf_context_data.sizeof"                     => sizeof(Llama::LibLlama::LlamaPerfContextData),
    "llama_perf_context_data.t_start_ms"                 => offsetof(Llama::LibLlama::LlamaPerfContextData, @t_start_ms),
    "llama_perf_context_data.t_load_ms"                  => offsetof(Llama::LibLlama::LlamaPerfContextData, @t_load_ms),
    "llama_perf_context_data.t_p_eval_ms"                => offsetof(Llama::LibLlama::LlamaPerfContextData, @t_p_eval_ms),
    "llama_perf_context_data.t_eval_ms"                  => offsetof(Llama::LibLlama::LlamaPerfContextData, @t_eval_ms),
    "llama_perf_context_data.n_p_eval"                   => offsetof(Llama::LibLlama::LlamaPerfContextData, @n_p_eval),
    "llama_perf_context_data.n_eval"                     => offsetof(Llama::LibLlama::LlamaPerfContextData, @n_eval),
    "llama_perf_context_data.n_reused"                   => offsetof(Llama::LibLlama::LlamaPerfContextData, @n_reused),
    "llama_perf_context_data.n_reallocs_same"            => offsetof(Llama::LibLlama::LlamaPerfContextData, @n_reallocs_same),
    "llama_perf_context_data.n_reallocs_diff"            => offsetof(Llama::LibLlama::LlamaPerfContextData, @n_reallocs_diff),
    "llama_model_tensor_buft_override.sizeof"            => sizeof(Llama::LibLlama::LlamaModelTensorBuftOverride),
    "llama_model_tensor_buft_override.pattern"           => offsetof(Llama::LibLlama::LlamaModelTensorBuftOverride, @pattern),
    "llama_model_tensor_buft_override.buft"              => offsetof(Llama::LibLlama::LlamaModelTensorBuftOverride, @buft),
    "llama_model_tensor_buft_override.buft.sizeof"       => sizeof(typeof(Llama::LibLlama::LlamaModelTensorBuftOverride.new.buft)),
    "llama_opt_params.sizeof"                            => sizeof(Llama::LibLlama::LlamaOptParams),
    "llama_opt_params.n_ctx_train"                       => offsetof(Llama::LibLlama::LlamaOptParams, @n_ctx_train),
    "llama_opt_params.param_filter"                      => offsetof(Llama::LibLlama::LlamaOptParams, @param_filter),
    "llama_opt_params.param_filter_ud"                   => offsetof(Llama::LibLlama::LlamaOptParams, @param_filter_ud),
    "llama_opt_params.get_opt_pars"                      => offsetof(Llama::LibLlama::LlamaOptParams, @get_opt_pars),
    "llama_opt_params.get_opt_pars_ud"                   => offsetof(Llama::LibLlama::LlamaOptParams, @get_opt_pars_ud),
    "llama_opt_params.optimizer_type"                    => offsetof(Llama::LibLlama::LlamaOptParams, @optimizer_type),
    "ggml_opt_optimizer_params.sizeof"                   => sizeof(Llama::LibLlama::GgmlOptOptimizerParams),
    "ggml_opt_optimizer_params.adamw"                    => offsetof(Llama::LibLlama::GgmlOptOptimizerParams, @adamw),
    "ggml_opt_optimizer_params.adamw.alpha"              => offsetof(Llama::LibLlama::GgmlOptOptimizerParams, @adamw) + offsetof(Llama::LibLlama::GgmlOptAdamwParams, @alpha),
    "ggml_opt_optimizer_params.adamw.beta1"              => offsetof(Llama::LibLlama::GgmlOptOptimizerParams, @adamw) + offsetof(Llama::LibLlama::GgmlOptAdamwParams, @beta1),
    "ggml_opt_optimizer_params.adamw.beta2"              => offsetof(Llama::LibLlama::GgmlOptOptimizerParams, @adamw) + offsetof(Llama::LibLlama::GgmlOptAdamwParams, @beta2),
    "ggml_opt_optimizer_params.adamw.eps"                => offsetof(Llama::LibLlama::GgmlOptOptimizerParams, @adamw) + offsetof(Llama::LibLlama::GgmlOptAdamwParams, @eps),
    "ggml_opt_optimizer_params.adamw.wd"                 => offsetof(Llama::LibLlama::GgmlOptOptimizerParams, @adamw) + offsetof(Llama::LibLlama::GgmlOptAdamwParams, @wd),
    "ggml_opt_optimizer_params.sgd"                      => offsetof(Llama::LibLlama::GgmlOptOptimizerParams, @sgd),
    "ggml_opt_optimizer_params.sgd.alpha"                => offsetof(Llama::LibLlama::GgmlOptOptimizerParams, @sgd) + offsetof(Llama::LibLlama::GgmlOptSgdParams, @alpha),
    "ggml_opt_optimizer_params.sgd.wd"                   => offsetof(Llama::LibLlama::GgmlOptOptimizerParams, @sgd) + offsetof(Llama::LibLlama::GgmlOptSgdParams, @wd),
  }
end

def compile_probe(source_path : String, executable_path : String, assets_dir : String) : Nil
  compiler = ENV.fetch("CC", "cc")
  error = IO::Memory.new
  status = Process.run(compiler, ["-std=c11", "-I#{assets_dir}", source_path, "-o", executable_path], error: error)
  return if status.success?

  STDERR.print error.to_s
  raise "Failed to compile C ABI probe with #{compiler}"
end

def run_probe(executable_path : String) : Hash(String, Int32)
  output = IO::Memory.new
  error = IO::Memory.new
  status = Process.run(executable_path, output: output, error: error)
  unless status.success?
    STDERR.print error.to_s
    raise "C ABI probe failed"
  end

  output.to_s.lines.to_h do |line|
    key, value = line.split('=', 2)
    {key, value.to_i32}
  end
end

assets_dir = File.expand_path("../assets", __DIR__)
source = File.tempfile("llama-abi", ".c")
executable_path = File.tempname("llama-abi")

begin
  source.print(C_PROBE)
  source.close
  compile_probe(source.path, executable_path, assets_dir)

  c_layout = run_probe(executable_path)
  crystal_layout.each do |key, crystal_value|
    c_value = c_layout[key]?
    if c_value != crystal_value
      STDERR.puts "ABI mismatch for #{key}: C=#{c_value || "missing"}, Crystal=#{crystal_value}"
      exit 1
    end
  end
ensure
  source.close
  source.delete
  File.delete?(executable_path)
end

puts "ABI layouts match for model, context, quantization and training parameters, embeddings, performance counters, and buffer overrides"
