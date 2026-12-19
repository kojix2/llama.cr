require "./context/error"

module Llama
  # Wrapper for the llama_context structure
  class Context
    include NativeResource

    # Creates a new Context instance for a model.
    #
    # Parameters:
    # - model: The Model to create a context for.
    # - n_ctx: Text context (default: 0). The maximum context size. If 0, uses the model default.
    # - n_batch: Logical maximum batch size that can be submitted to llama_decode (default: 512).
    # - n_threads: Number of threads to use for generation (default: 0). If 0, uses the number of hardware threads.
    # - n_threads_batch: Number of threads to use for batch processing (default: 0). If 0, uses the number of hardware threads.
    # - embeddings: Extract embeddings (default: false). Pooled embeddings suppress logits.
    # - offload_kqv: Whether to offload the KQV ops (including the KV cache) to GPU (default: false). Requires a GPU build of llama.cpp.
    # - op_offload: Whether to offload host tensor operations to a device (default: false). Requires a supported backend.
    # - moe_cache_size: Device cache size in bytes for MoE experts kept in host memory (default: 0, disabled). Experimental.
    #
    # Raises:
    # - Llama::Context::Error if the context cannot be created.
    def initialize(
      model : Model,
      n_ctx : UInt32 = 0,          # The maximum context size (0 = use model default)
      n_batch : UInt32 = 512,      # The maximum batch size
      n_threads : Int32 = 0,       # Number of threads for generation
      n_threads_batch : Int32 = 0, # Number of threads for batch processing
      embeddings : Bool = false,   # Enable or disable embeddings
      offload_kqv : Bool = false,  # Offload KQV to GPU
      op_offload : Bool = false,   # Offload host tensor operations to device
      n_ubatch : UInt32 = 512,     # The physical maximum batch size
      n_seq_max : UInt32 = 1,      # Maximum number of independent sequences
      pooling_type : LibLlama::LlamaPoolingType = LibLlama::LlamaPoolingType::UNSPECIFIED,
      moe_cache_size : UInt64 = 0_u64,
    )
      @operation_mutex = Mutex.new
      @closing = false
      @operation_owner = nil.as(Fiber?)
      @native_active = false
      @model = model
      @adapters_lora = [] of AdapterLora
      @adapter_lora_scales = [] of Float32
      @handle = Pointer(LibLlama::LlamaContext).null
      @registered_context = false
      child_lease = @model.begin_child_creation!

      begin
        params = LibLlama.llama_context_default_params

        params.n_ctx = n_ctx
        params.n_batch = n_batch
        params.n_ubatch = n_ubatch
        params.n_seq_max = n_seq_max
        params.n_threads = n_threads
        params.n_threads_batch = n_threads_batch
        params.embeddings = embeddings
        params.pooling_type = pooling_type
        params.offload_kqv = offload_kqv
        params.op_offload = op_offload
        params.moe_cache_size = moe_cache_size
        params.swa_full = true
        @handle = LibLlama.llama_init_from_model(child_lease.handle, params)

        if @handle.null?
          error_msg = Llama.format_error(
            "Failed to create context",
            -4, # Context creation error
            "n_ctx: #{n_ctx}, n_batch: #{n_batch}, n_threads: #{n_threads}, n_threads_batch: #{n_threads_batch}, embeddings: #{embeddings}, offload_kqv: #{offload_kqv}, op_offload: #{op_offload}, moe_cache_size: #{moe_cache_size}"
          )
          raise Context::Error.new(error_msg)
        end

        Llama.register_context
        @registered_context = true
        @model.commit_child_creation!(child_lease, self)
      rescue ex
        begin
          unless @handle.null?
            LibLlama.llama_free(@handle)
            @handle = Pointer(LibLlama::LlamaContext).null
          end
          if @registered_context
            Llama.unregister_context
            @registered_context = false
          end
        ensure
          @model.cancel_child_creation!(child_lease)
        end
        raise ex
      end
    end

    def initialize(model : Model, options : ContextOptions)
      initialize(
        model,
        n_ctx: options.context_size,
        n_batch: options.batch_size,
        n_threads: options.threads || 0,
        n_threads_batch: options.batch_threads || 0,
        embeddings: options.embeddings,
        offload_kqv: options.offload_kqv,
        op_offload: options.op_offload,
        n_ubatch: options.micro_batch_size,
        moe_cache_size: options.moe_cache_size
      )
    end

    private def sync_adapters_lora! : Int32
      if @adapters_lora.empty?
        return LibLlama.llama_set_adapters_lora(unsafe_handle!, Pointer(Pointer(LibLlama::LlamaAdapterLora)).null, 0, Pointer(Float32).null)
      end

      adapters = @adapters_lora.map(&.unsafe_handle!)
      scales = @adapter_lora_scales

      LibLlama.llama_set_adapters_lora(
        unsafe_handle!,
        adapters.to_unsafe.as(Pointer(Pointer(LibLlama::LlamaAdapterLora))),
        adapters.size,
        scales.to_unsafe
      )
    end

    # Returns the memory for this context (modern API)
    #
    # The memory system provides unified access to various memory types:
    # - Standard KV cache (llama_kv_cache_unified)
    # - SWA (Sliding Window Attention) cache
    # - Recurrent layer memory
    # - Hybrid attention/recurrent models
    #
    # Returns:
    # - A Memory instance
    def memory : Memory
      ensure_open!
      Memory.new(self)
    end

    # Returns the context window size (n_ctx)
    def n_ctx : UInt32
      with_native_handle { |handle| LibLlama.llama_n_ctx(handle) }
    end

    # Returns the sequence context window size (n_ctx_seq)
    def n_ctx_seq : UInt32
      with_native_handle { |handle| LibLlama.llama_n_ctx_seq(handle) }
    end

    # Returns the logical batch size (n_batch)
    def n_batch : UInt32
      with_native_handle { |handle| LibLlama.llama_n_batch(handle) }
    end

    # Returns the micro-batch size (n_ubatch)
    def n_ubatch : UInt32
      with_native_handle { |handle| LibLlama.llama_n_ubatch(handle) }
    end

    # Returns the maximum number of sequence IDs per token (n_seq_max)
    def n_seq_max : UInt32
      with_native_handle { |handle| LibLlama.llama_n_seq_max(handle) }
    end

    # Returns the number of threads used for generation
    def n_threads : Int32
      with_native_handle { |handle| LibLlama.llama_n_threads(handle) }
    end

    # Returns the number of threads used for batch processing
    def n_threads_batch : Int32
      with_native_handle { |handle| LibLlama.llama_n_threads_batch(handle) }
    end

    # Returns whether this context currently attends only to past tokens.
    def causal_attention? : Bool
      with_native_handle { |handle| LibLlama.llama_get_causal_attn(handle) }
    end

    # Changes causal attention between operations. Non-causal attention requires
    # each input batch to fit in a single micro-batch.
    def causal_attention=(enabled : Bool) : Bool
      with_operation do
        LibLlama.llama_set_causal_attn(unsafe_handle!, enabled)
      end
      enabled
    end

    # Returns the state manager for this context
    def state : State
      ensure_open!
      State.new(self)
    end

    # Yields self to the block and frees the context when the block returns.
    #
    # The resources are released deterministically without calling `#free`
    # manually.
    #
    # Returns:
    # - The value of the block
    def open(& : self -> _)
      yield self
    ensure
      free
    end

    # Releases the underlying C resources
    #
    # Calling this method multiple times is safe; only the first call
    # releases the resources. The finalizer also calls this method, so
    # manual calls are only needed to release resources deterministically,
    # for example before process exit.
    def free : Nil
      close
    end

    # Releases the native context unless a high-level operation is active.
    def close : Nil
      @operation_mutex.synchronize do
        return if @handle.null?
        raise BusyError.new(self.class.to_s) if @closing || @operation_owner || @native_active
        @closing = true
      end
      begin
        cleanup
      ensure
        @operation_mutex.synchronize { @closing = false }
      end
    end

    # Returns whether the native context has been released.
    def closed? : Bool
      @closing || @handle.null?
    end

    # Returns whether a high-level operation currently owns this context.
    # :nodoc:
    def busy? : Bool
      @operation_mutex.synchronize { !@operation_owner.nil? || @native_active }
    end

    # Returns a checked native handle for internal wrapper use.
    # :nodoc:
    def unsafe_handle! : LibLlama::LlamaContext*
      ensure_open!
      @handle
    end

    # Keeps the context and its model alive during a native call.
    # :nodoc:
    def with_native_handle(& : LibLlama::LlamaContext* -> T) : T forall T
      ensure_open!
      @model.with_native_handle do
        handle = @operation_mutex.synchronize do
          ensure_open!
          owner = @operation_owner
          if @native_active || (owner && !owner.same?(Fiber.current))
            raise BusyError.new(self.class.to_s)
          end
          @native_active = true
          @handle
        end
        begin
          yield handle
        ensure
          @operation_mutex.synchronize { @native_active = false }
        end
      end
    end

    private def cleanup
      # Free the context handle
      if @handle && !@handle.null?
        LibLlama.llama_free(@handle)
        @handle = Pointer(LibLlama::LlamaContext).null
        @adapters_lora.each(&.unregister_attachment(self))
        @adapters_lora.clear
        @adapter_lora_scales.clear
        if @registered_context
          Llama.unregister_context
          @registered_context = false
        end
        @model.unregister_child(self)
      end
    end

    # Generates a response in a chat conversation
    #
    # Parameters:
    # - messages: Array of chat messages
    # - max_tokens: Maximum number of tokens to generate
    # - temperature: Sampling temperature
    # - template: Optional chat template (nil to use model's default)
    #
    # Returns:
    # - The generated response text
    #
    # Raises:
    # - ArgumentError if parameters are invalid
    # - Llama::Context::Error if text generation fails
    # - Llama::TokenizationError if the prompt cannot be tokenized
    def chat(
      messages : Array(ChatMessage),
      max_tokens : Int32 = 128,
      temperature : Float32 = 0.8,
      template : String? = nil,
    ) : String
      ensure_open!
      # Validate parameters
      if max_tokens <= 0
        raise ArgumentError.new("max_tokens must be positive")
      end

      if temperature < 0
        raise ArgumentError.new("temperature must be non-negative")
      end

      if messages.empty?
        raise ArgumentError.new("messages array cannot be empty")
      end

      # Apply chat template
      template_to_use = template || @model.chat_template
      if template_to_use.nil?
        error_msg = Llama.format_error(
          "No chat template available",
          nil,
          "model does not provide a default chat template and none was specified"
        )
        raise Context::Error.new(error_msg)
      end

      begin
        prompt = Llama.apply_chat_template(template_to_use, messages, true)
      rescue ex
        error_msg = Llama.format_error(
          "Failed to apply chat template",
          nil,
          ex.message
        )
        raise Context::Error.new(error_msg)
      end

      # Generate text using the prompt
      generate(prompt, max_tokens, temperature)
    end

    # High-level batch processing methods

    # Process a sequence of tokens
    #
    # Parameters:
    # - tokens: Array of token IDs to process
    # - compute_logits_for_last: Whether to compute logits only for the last token
    # - seq_ids: Sequence IDs to use for all tokens
    # - n_seq_max: Maximum number of sequence IDs per token (default: 8)
    #
    # Returns:
    # - The result of the decode operation (0 on success)
    #
    # Raises:
    # - Llama::Batch::Error on error
    def process_tokens(tokens : Array(Int32), compute_logits_for_last : Bool = true, seq_ids : Array(Int32)? = nil, n_seq_max : Int32 = 8) : Int32
      if tokens.empty?
        raise ArgumentError.new("tokens array cannot be empty")
      end

      decode_tokens(tokens, compute_logits_for_last, seq_ids, n_seq_max)
    end

    # Process multiple prompts in batch
    #
    # Parameters:
    # - prompts: Array of text prompts to process
    # - compute_logits_for_last: Whether to compute logits only for the last token of each prompt
    #
    # Returns:
    # - Array of decode operation results (0 on success)
    #
    # Raises:
    # - Llama::Batch::Error on error
    # - Llama::TokenizationError if a prompt cannot be tokenized
    def process_prompts(prompts : Array(String)) : Array(Int32)
      if prompts.empty?
        raise ArgumentError.new("prompts array cannot be empty")
      end

      results = [] of Int32

      prompts.each_with_index do |prompt, i|
        tokens = @model.vocab.tokenize(prompt)

        if tokens.empty?
          error_msg = Llama.format_error(
            "Tokenization resulted in empty token array",
            -6, # Tokenization error
            "prompt index: #{i}"
          )
          raise Llama::TokenizationError.new(error_msg)
        end

        memory.clear
        results << decode_tokens(tokens, true, nil, 8, "Prompt")
      rescue ex : Llama::TokenizationError
        raise ex
      rescue ex
        error_msg = Llama.format_error(
          "Failed to process prompt",
          -3, # Batch processing error
          "prompt index: #{i}, error: #{ex.message}"
        )
        raise Batch::Error.new(error_msg)
      end

      results
    end

    # Process embeddings
    #
    # Parameters:
    # - embeddings: Array of embedding vectors
    # - seq_ids: Sequence IDs to use for all embeddings
    # - n_seq_max: Maximum number of sequence IDs per token (default: 8)
    #
    # Returns:
    # - The result of the decode operation (0 on success)
    #
    # Raises:
    # - Llama::Batch::Error on error
    def process_embeddings(embeddings : Array(Array(Float32)), seq_ids : Array(Int32)? = nil, n_seq_max : Int32 = 8) : Int32
      if embeddings.empty?
        raise ArgumentError.new("embeddings array cannot be empty")
      end

      batch = Batch.for_embeddings(embeddings, seq_ids, n_seq_max)
      decode_owned_batch(batch)
    end

    # Creates a token batch with absolute token positions.
    #
    # Parameters:
    # - tokens: Tokens to process
    # - pos_offset: Absolute position of the first token
    # - compute_logits_for_last: Whether to compute logits only for the last token
    # - compute_logits: Whether to compute logits for this batch
    #
    # Returns:
    # - A prepared Batch ready for processing
    private def token_batch(
      tokens : Array(Int32),
      pos_offset : Int32,
      compute_logits_for_last : Bool = true,
      compute_logits : Bool = true,
      seq_ids : Array(Int32)? = nil,
      n_seq_max : Int32 = 8,
    ) : Batch
      batch = Batch.from_tokens(tokens, compute_logits_for_last, seq_ids, n_seq_max)

      tokens.size.times do |i|
        batch.to_unsafe.pos[i] = pos_offset + i
        needs_logits = compute_logits && (!compute_logits_for_last || i == tokens.size - 1)
        batch.to_unsafe.logits[i] = needs_logits ? 1_i8 : 0_i8
      end

      batch
    end

    # Decodes tokens in chunks no larger than n_batch.
    #
    # llama_decode rejects batches larger than the context's logical batch size.
    # Prompt prefill can still be longer than n_batch, so split tokens while keeping
    # absolute positions continuous and requesting logits only for the final token.
    private def decode_tokens(
      tokens : Array(Int32),
      compute_logits_for_last : Bool = true,
      seq_ids : Array(Int32)? = nil,
      n_seq_max : Int32 = 8,
      label : String = "Token sequence",
      require_success : Bool = false,
    ) : Int32
      context_size = n_ctx_seq.to_i
      if tokens.size > context_size
        error_msg = Llama.format_error(
          "#{label} exceeds context size",
          -10, # Invalid parameter error
          "tokens: #{tokens.size}, n_ctx: #{context_size}"
        )
        raise Context::Error.new(error_msg)
      end

      batch_size = n_batch.to_i
      if batch_size <= 0
        error_msg = Llama.format_error(
          "Invalid batch size",
          -10, # Invalid parameter error
          "n_batch: #{batch_size}"
        )
        raise Context::Error.new(error_msg)
      end

      offset = 0
      result = 0
      while offset < tokens.size
        chunk_size = Math.min(batch_size, tokens.size - offset)
        chunk = tokens[offset, chunk_size]
        is_last_chunk = offset + chunk_size == tokens.size
        compute_chunk_logits = !compute_logits_for_last || is_last_chunk
        batch = token_batch(chunk, offset, compute_logits_for_last, compute_chunk_logits, seq_ids, n_seq_max)
        result = if require_success
                   decode_owned_batch!(batch)
                   0
                 else
                   decode_owned_batch(batch)
                 end
        offset += chunk_size
      end
      result
    end

    # Decodes the prompt in chunks no larger than n_batch.
    private def decode_prompt(input_tokens : Array(Int32), cancellation : Cancellation? = nil) : Bool
      context_size = n_ctx_seq.to_i
      if input_tokens.size > context_size
        raise Context::Error.new("Prompt exceeds context size [tokens: #{input_tokens.size}, n_ctx: #{context_size}]")
      end

      batch_size = n_batch.to_i
      raise Context::Error.new("Invalid batch size: #{batch_size}") if batch_size <= 0

      offset = 0
      while offset < input_tokens.size
        return false if cancellation.try(&.cancelled?)
        chunk_size = Math.min(batch_size, input_tokens.size - offset)
        chunk = input_tokens[offset, chunk_size]
        is_last_chunk = offset + chunk_size == input_tokens.size
        decode_owned_batch!(token_batch(chunk, offset, true, is_last_chunk))
        offset += chunk_size
      end
      true
    end

    # Prepares a batch for one generated token.
    private def generated_token_batch(token : Int32, pos : Int32) : Batch
      token_batch([token], pos, true)
    end

    # Decodes a temporary batch and releases its native storage immediately.
    private def decode_owned_batch(batch : Batch) : Int32
      decode(batch)
    ensure
      batch.free
    end

    # Decodes a temporary batch through the checked path and releases its native
    # storage even when validation or native decoding fails.
    private def decode_owned_batch!(batch : Batch) : Nil
      decode!(batch)
    ensure
      batch.free
    end

    # Generates text using a sampler chain
    #
    # Parameters:
    # - prompt: The input prompt
    # - sampler: The sampler chain to use
    # - max_tokens: Maximum number of tokens to generate (must be positive)
    #
    # Returns:
    # - The generated text
    #
    # Raises:
    # - ArgumentError if parameters are invalid
    # - Llama::Context::Error if text generation fails
    # - Llama::TokenizationError if the prompt cannot be tokenized
    # - Llama::Sampler::Error if sampling fails
    def generate_with_sampler(prompt : String, sampler : SamplerChain, max_tokens : Int32 = 128) : String
      operation_started = false
      begin_operation!
      operation_started = true
      generate_with_sampler_impl(prompt, sampler, max_tokens)
    ensure
      end_operation! if operation_started
    end

    private def generate_with_sampler_impl(prompt : String, sampler : SamplerChain, max_tokens : Int32) : String
      # Validate parameters
      if max_tokens <= 0
        raise ArgumentError.new("max_tokens must be positive")
      end

      sampler.reset

      # Use the internal generation method with a custom token sampler
      generate_internal(prompt, max_tokens) do |_logits|
        # llama_sampler_sample applies, selects, and accepts exactly once.
        sampler.sample(self)
      rescue ex
        error_msg = Llama.format_error(
          "Sampling failed",
          -9, # Sampling error
          ex.message
        )
        raise Sampler::Error.new(error_msg)
      end
    end

    # Processes a batch of tokens with the encoder part of the model
    #
    # This function is used for encoder-decoder models to encode the input
    # before generating text with the decoder.
    #
    # Parameters:
    # - batch: The batch to process (can be a LibLlama::LlamaBatch or a Batch instance)
    #
    # Returns:
    # - 0 on success
    # - < 0 on error
    #
    # Raises:
    # - Llama::Batch::Error on error
    def encode(batch : LibLlama::LlamaBatch | Batch) : Int32
      with_batch_handle(batch) do |handle, batch_ptr, capacity|
        validate_batch_for_decode!(handle, batch_ptr, capacity)
        result = LibLlama.llama_encode(handle, batch_ptr)

        if result < 0
          error_msg = Llama.format_error(
            "Failed to encode batch",
            result,
            "batch size: #{batch_ptr.n_tokens}"
          )
          raise Batch::Error.new(error_msg)
        end

        result
      end
    end

    # Processes an encoder batch and requires native encoding to succeed.
    # :nodoc:
    def encode!(batch : LibLlama::LlamaBatch | Batch) : Nil
      with_batch_handle(batch) do |handle, batch_ptr, capacity|
        validate_batch_for_decode!(handle, batch_ptr, capacity)
        result = LibLlama.llama_encode(handle, batch_ptr)
        return if result == 0

        raise DecodeError.new("llama_encode", result, DecodeError.reason_for(result), batch_ptr.n_tokens)
      end
    end

    # Processes a batch of tokens with the decoder part of the model
    #
    # Parameters:
    # - batch: The batch to process (can be a LibLlama::LlamaBatch or a Batch instance)
    #
    # Returns:
    # - 0 on success
    # - 1 if no KV slot was found for the batch
    # - 2 if decoding was aborted
    # - -1 if the batch is invalid
    # - < -1 on fatal error
    #
    # Raises:
    # - Llama::Batch::Error on error
    def decode(batch : LibLlama::LlamaBatch | Batch) : Int32
      with_batch_handle(batch) do |handle, batch_ptr, capacity|
        result = decode_native(handle, batch_ptr, capacity)
        if result < 0
          error_msg = Llama.format_error(
            "Failed to decode batch",
            result,
            "batch size: #{batch_ptr.n_tokens}"
          )
          raise Batch::Error.new(error_msg)
        end

        result
      end
    end

    # Processes a batch and requires native decoding to succeed.
    #
    # Unlike `decode`, which preserves the historical positive-status return
    # behavior, this method raises `DecodeError` for every non-zero result.
    # Higher-level generation and embedding algorithms should use this method so
    # they never sample or read outputs after an incomplete decode.
    def decode!(batch : LibLlama::LlamaBatch | Batch) : Nil
      with_batch_handle(batch) do |handle, batch_ptr, capacity|
        result = decode_native(handle, batch_ptr, capacity)
        return if result == 0

        raise DecodeError.new("llama_decode", result, DecodeError.reason_for(result), batch_ptr.n_tokens)
      end
    end

    private def with_batch_handle(batch : LibLlama::LlamaBatch | Batch, & : LibLlama::LlamaContext*, LibLlama::LlamaBatch, Int32? -> T) : T forall T
      with_native_handle do |handle|
        if batch.is_a?(Batch)
          batch.with_native_handle { |batch_ptr| yield handle, batch_ptr, batch.n_seq_max }
        else
          yield handle, batch, nil
        end
      end
    end

    private def decode_native(handle : LibLlama::LlamaContext*, batch : LibLlama::LlamaBatch, capacity : Int32?) : Int32
      validate_batch_for_decode!(handle, batch, capacity)
      LibLlama.llama_decode(handle, batch)
    end

    private def validate_batch_for_decode!(handle : LibLlama::LlamaContext*, batch : LibLlama::LlamaBatch, capacity : Int32?) : Nil
      validate_batch_token_count!(batch, LibLlama.llama_n_batch(handle).to_i)
      micro_batch_size = LibLlama.llama_n_ubatch(handle)
      if !LibLlama.llama_get_causal_attn(handle) && batch.n_tokens > micro_batch_size
        raise Batch::Error.new("Non-causal attention requires the batch to fit in one micro-batch (#{batch.n_tokens} tokens > #{micro_batch_size})")
      end
      validate_batch_positions!(batch, LibLlama.llama_n_ctx_seq(handle).to_i)
      validate_batch_sequence_ids!(batch, Math.min(capacity || Int32::MAX, LibLlama.llama_n_seq_max(handle).to_i))
      validate_batch_logits!(batch)
    end

    private def validate_batch_token_count!(batch : LibLlama::LlamaBatch, batch_size : Int32) : Nil
      if batch.n_tokens <= 0
        error_msg = Llama.format_error(
          "Cannot decode empty batch",
          -3,
          "n_tokens: #{batch.n_tokens}"
        )
        raise Batch::Error.new(error_msg)
      end

      if batch.n_tokens > batch_size
        error_msg = Llama.format_error(
          "Batch exceeds n_batch",
          -3, # Batch processing error
          "batch size: #{batch.n_tokens}, n_batch: #{batch_size}"
        )
        raise Batch::Error.new(error_msg)
      end
    end

    private def validate_batch_positions!(batch : LibLlama::LlamaBatch, context_size : Int32) : Nil
      unless batch.pos.null?
        batch.n_tokens.times do |i|
          pos = batch.pos[i]
          if pos < 0 || pos >= context_size
            error_msg = Llama.format_error(
              "Token position out of bounds",
              -10,
              "position #{pos} at index #{i}, n_ctx: #{context_size}"
            )
            raise Batch::Error.new(error_msg)
          end
        end
      end
    end

    private def validate_batch_sequence_ids!(batch : LibLlama::LlamaBatch, max_sequences : Int32) : Nil
      if !batch.n_seq_id.null? && !batch.seq_id.null?
        batch.n_tokens.times do |i|
          n_seq = batch.n_seq_id[i]
          if n_seq <= 0 || n_seq > max_sequences
            error_msg = Llama.format_error(
              "Invalid sequence ID count",
              -10,
              "n_seq_id[#{i}] = #{n_seq}"
            )
            raise Batch::Error.new(error_msg)
          end

          if batch.seq_id[i].null?
            error_msg = Llama.format_error(
              "Null sequence ID pointer",
              -10,
              "seq_id[#{i}] is null"
            )
            raise Batch::Error.new(error_msg)
          end

          n_seq.times do |j|
            seq_id = batch.seq_id[i][j]
            if seq_id < 0
              error_msg = Llama.format_error(
                "Invalid sequence ID",
                -10,
                "seq_id[#{i}][#{j}] = #{seq_id}"
              )
              raise Batch::Error.new(error_msg)
            end
          end
        end
      end
    end

    private def validate_batch_logits!(batch : LibLlama::LlamaBatch) : Nil
      unless batch.logits.null?
        batch.n_tokens.times do |i|
          logits = batch.logits[i]
          next if logits == 0 || logits == 1

          error_msg = Llama.format_error(
            "Invalid logits flag",
            -10,
            "logits[#{i}] = #{logits}"
          )
          raise Batch::Error.new(error_msg)
        end
      end
    end

    # Gets the logits for a specific output index.
    #
    # Parameters:
    # - i: Output index (negative indices access from the end; -1 is latest)
    #
    # Returns:
    # - A pointer to the logits array for the specified output, or nil if unavailable
    def logits_ith(i : Int32) : Pointer(Float32)?
      ptr = with_native_handle { |handle| LibLlama.llama_get_logits_ith(handle, i) }
      ptr.null? ? nil : ptr
    end

    # Copies logits for the requested output. Backend sampling returns one
    # value per candidate rather than one per vocabulary entry.
    def logits_copy(i : Int32 = -1) : Array(Float32)?
      with_native_handle do |handle|
        sampled = LibLlama.llama_get_sampled_logits_ith(handle, i)
        unless sampled.null?
          count = LibLlama.llama_get_sampled_logits_count_ith(handle, i)
          return Array(Float32).new(count) { |j| sampled[j] }
        end

        ptr = LibLlama.llama_get_logits_ith(handle, i)
        ptr.null? ? nil : Array(Float32).new(@model.vocab.n_tokens) { |j| ptr[j] }
      end
    end

    # Gets the logits for the latest output token.
    #
    # Returns:
    # - A pointer to the logits array
    def logits : Pointer(Float32)
      ptr = logits_ith(-1)

      if ptr.nil?
        error_msg = Llama.format_error(
          "Failed to get logits",
          nil,
          "logits pointer is null"
        )
        raise Context::Error.new(error_msg)
      end

      ptr
    end

    # Generates text from a prompt
    #
    # Parameters:
    # - prompt: The input prompt
    # - max_tokens: Maximum number of tokens to generate (must be positive)
    # - temperature: Sampling temperature (0.0 = greedy, 1.0 = more random)
    #
    # Returns:
    # - The generated text
    #
    # Raises:
    # - ArgumentError if parameters are invalid
    # - Llama::Context::Error if text generation fails
    # - Llama::TokenizationError if the prompt cannot be tokenized
    def generate(prompt : String, max_tokens : Int32 = 128, temperature : Float32 = 0.8) : String
      operation_started = false
      begin_operation!
      operation_started = true
      generate_impl(prompt, max_tokens, temperature)
    ensure
      end_operation! if operation_started
    end

    private def generate_impl(prompt : String, max_tokens : Int32, temperature : Float32) : String
      # Validate parameters
      if max_tokens <= 0
        raise ArgumentError.new("max_tokens must be positive")
      end

      if temperature < 0
        raise ArgumentError.new("temperature must be non-negative")
      end

      # Empty prompts are allowed when tokenization supplies a special token.

      options = GenerationOptions.new(
        max_tokens: max_tokens,
        sampling: Sampling.temperature(temperature)
      )
      Generator.new(self, options).generate(prompt) { |_chunk| }.text
    end

    private def begin_operation! : Nil
      ensure_open!
      @model.begin_operation!
      begin
        @operation_mutex.synchronize do
          ensure_open!
          raise BusyError.new(self.class.to_s) if @operation_owner || @native_active
          @operation_owner = Fiber.current
        end
      rescue ex
        @model.end_operation!
        raise ex
      end
    end

    private def end_operation! : Nil
      @operation_mutex.synchronize { @operation_owner = nil }
      @model.end_operation!
    end

    # Runs an internal high-level facade operation under the same exclusive
    # context/model lease used by generation.
    # :nodoc:
    def with_operation(& : -> T) : T forall T
      operation_started = false
      begin_operation!
      operation_started = true
      yield
    ensure
      end_operation! if operation_started
    end

    # Generates a typed result through the shared high-level engine.
    def complete(prompt : String, options : GenerationOptions = GenerationOptions.new, &block : GenerationChunk ->) : Generation
      operation_started = false
      begin_operation!
      operation_started = true
      Generator.new(self, options).generate(prompt, &block)
    ensure
      end_operation! if operation_started
    end

    def complete(prompt : String, options : GenerationOptions = GenerationOptions.new) : Generation
      complete(prompt, options) { |_chunk| }
    end

    # Internal primitives used by Generator while it owns the operation guard.
    # :nodoc:
    def generator_model : Model
      @model
    end

    # :nodoc:
    def generator_prefill(tokens : Array(Token), cancellation : Cancellation? = nil) : Bool
      memory.clear
      decode_prompt(tokens, cancellation)
    end

    # :nodoc:
    def generator_decode(token : Token, position : Int32) : Nil
      decode_owned_batch!(generated_token_batch(token, position))
    end

    # Internal implementation of text generation
    #
    # Parameters:
    # - prompt: The input prompt
    # - max_tokens: Maximum number of tokens to generate
    # - &token_sampler: Block that samples the next token given logits
    #
    # Returns:
    # - The generated text
    #
    # Yields:
    # - logits: Pointer to logits array
    #
    # Raises:
    # - ArgumentError if input tokens are empty
    # - Llama::TokenizationError if the prompt cannot be tokenized
    # - Llama::Batch::Error if batch processing fails
    # - Llama::Context::Error if text generation fails
    private def generate_internal(prompt : String, max_tokens : Int32, &token_sampler : Pointer(Float32) -> Int32) : String
      # Tokenize the prompt
      begin
        input_tokens = @model.vocab.tokenize(prompt)
      rescue ex
        error_msg = Llama.format_error(
          "Failed to tokenize prompt",
          -6, # Tokenization error
          ex.message
        )
        raise Llama::TokenizationError.new(error_msg)
      end

      # Ensure input tokens are not empty
      if input_tokens.empty?
        error_msg = Llama.format_error(
          "Tokenization resulted in empty token array",
          -6, # Tokenization error
          "prompt length: #{prompt.size}"
        )
        raise Llama::TokenizationError.new(error_msg)
      end

      # Initialize the result string
      output_tokens = [] of Int32

      # Current position in the sequence
      pos = input_tokens.size

      # High-level generation starts a fresh sequence. Stateful continuation is
      # available through the lower-level decode/process_tokens APIs.
      memory.clear

      # Process the prompt first. Long prompts are split by n_batch, while
      # prompts beyond n_ctx are rejected before llama_decode can fail.
      decode_prompt(input_tokens)

      context_size = n_ctx_seq.to_i

      # Generate up to max_tokens
      max_tokens.times do |i|
        break if pos > context_size

        # Get the logits for the last token
        logits = self.logits

        # Sample the next token using the provided sampler
        next_token = token_sampler.call(logits)

        # Check for end-of-generation tokens such as EOS or EOT.
        break if @model.vocab.eog?(next_token)

        output_tokens << next_token

        token_pos = pos
        pos += 1
        break if i == max_tokens - 1 || token_pos >= context_size

        # Process the generated token so the next iteration can sample from it
        decode_owned_batch!(generated_token_batch(next_token, token_pos))
      rescue ex : Batch::Error | DecodeError | Llama::TokenizationError
        raise ex
      rescue ex
        error_msg = Llama.format_error(
          "Text generation failed",
          nil,
          "at token position: #{pos}, error: #{ex.message}"
        )
        raise Context::Error.new(error_msg)
      end

      @model.vocab.detokenize(output_tokens)
    end

    # Returns the raw pointer to the underlying llama_context structure
    def to_unsafe
      @handle
    end

    # Frees the resources associated with this context
    def finalize
      close
    rescue
      # Finalizers are a best-effort fallback and must never raise.
    end

    # Print performance information for this context
    #
    # This method prints performance statistics about the context to STDERR.
    # It's useful for debugging and performance analysis.
    def print_perf
      with_native_handle { |handle| LibLlama.llama_perf_context_print(handle) }
    end

    # Copies native diagnostic counters, including graph reallocations.
    # Use Generation#usage for application-level timing.
    def perf : LibLlama::LlamaPerfContextData
      with_native_handle { |handle| LibLlama.llama_perf_context(handle) }
    end

    # Reset performance counters for this context
    #
    # This method resets all performance counters for the context.
    def reset_perf
      with_native_handle { |handle| LibLlama.llama_perf_context_reset(handle) }
    end

    # NOTE: llama_memory_breakdown_print was removed in llama.cpp b9297.
    def print_memory_breakdown
      raise Error.new("print_memory_breakdown is not supported on llama.cpp b9297+")
    end

    # Attaches a LoRA adapter to this context
    #
    # Parameters:
    # - adapter: The LoRA adapter to attach
    # - scale: Scaling factor for the adapter (default: 1.0)
    #
    # Returns:
    # - 0 on success, non-zero on error
    #
    # Raises:
    # - Llama::Context::Error if the adapter cannot be attached
    def attach_adapter_lora(adapter : AdapterLora, scale : Float32 = 1.0) : Int32
      if adapter.model != @model
        raise Context::Error.new("LoRA adapter was loaded for a different model")
      end

      with_operation do
        existing_index = @adapters_lora.index(adapter)
        previous_scale = nil.as(Float32?)
        attachment_lease = nil.as(AdapterLora::AttachmentLease?)

        if existing_index
          adapter.unsafe_handle!
          previous_scale = @adapter_lora_scales[existing_index]
          @adapter_lora_scales[existing_index] = scale
        else
          attachment_lease = adapter.begin_attachment!
          @adapters_lora << adapter
          @adapter_lora_scales << scale
        end

        result = sync_adapters_lora!
        if result != 0
          raise Context::Error.new(Llama.format_error("Failed to attach LoRA adapter", result, "scale: #{scale}"))
        end

        if lease = attachment_lease
          adapter.finish_attachment(lease, self, true)
          attachment_lease = nil
        end
        result
      rescue ex
        if existing_index
          if scale_to_restore = previous_scale
            @adapter_lora_scales[existing_index] = scale_to_restore
          end
        elsif @adapters_lora.last? == adapter
          @adapters_lora.pop
          @adapter_lora_scales.pop
        end
        if lease = attachment_lease
          adapter.finish_attachment(lease, self, false)
        end
        raise ex
      end
    end

    # Detaches a LoRA adapter from this context
    #
    # Parameters:
    # - adapter: The LoRA adapter to detach
    #
    # Returns:
    # - 0 on success, non-zero on error
    #
    # Raises:
    # - Llama::Context::Error if the adapter cannot be detached
    def detach_adapter_lora(adapter : AdapterLora) : Int32
      with_operation do
        index = @adapters_lora.index(adapter)

        next 0 unless index

        old_adapter = @adapters_lora.delete_at(index)
        old_scale = @adapter_lora_scales.delete_at(index)

        result = sync_adapters_lora!

        if result != 0
          @adapters_lora.insert(index, old_adapter)
          @adapter_lora_scales.insert(index, old_scale)
          raise Context::Error.new(Llama.format_error("Failed to detach LoRA adapter", result, nil))
        end

        adapter.unregister_attachment(self)
        result
      end
    end

    # Clears all LoRA adapters from this context
    def clear_adapters_lora
      with_operation do
        old_adapters = @adapters_lora.dup
        old_scales = @adapter_lora_scales.dup
        @adapters_lora.clear
        @adapter_lora_scales.clear

        result = sync_adapters_lora!

        if result != 0
          @adapters_lora.concat(old_adapters)
          @adapter_lora_scales.concat(old_scales)
          raise Context::Error.new(Llama.format_error("Failed to clear LoRA adapters", result, nil))
        end

        old_adapters.each(&.unregister_attachment(self))
      end
    end

    # Applies a control vector to the LoRA adapter
    #
    # Parameters:
    # - data: The control vector data
    # - n_embd: Embedding dimension per layer
    # - il_start: Start layer index (inclusive, 1-based)
    # - il_end: End layer index (inclusive, 1-based)
    #
    # Returns:
    # - 0 on success, non-zero on error
    #
    # Raises:
    # - Llama::Context::Error if the control vector cannot be applied
    def apply_adapter_cvec(data : Slice(Float32), n_embd : Int32, il_start : Int32, il_end : Int32) : Int32
      result = with_native_handle do |handle|
        LibLlama.llama_set_adapter_cvec(handle, data, data.size, n_embd, il_start, il_end)
      end

      if result < 0
        error_msg = Llama.format_error(
          "Failed to apply LoRA control vector",
          result,
          "n_embd: #{n_embd}, il_start: #{il_start}, il_end: #{il_end}, data size: #{data.size}"
        )
        raise Context::Error.new(error_msg)
      end

      result
    end

    # Sets whether the model is in embeddings mode or not
    # If true, embeddings will be returned but logits will not
    #
    # Parameters:
    # - enabled: Whether to enable embeddings mode
    def embeddings=(enabled : Bool)
      with_native_handle { |handle| LibLlama.llama_set_embeddings(handle, enabled) }
    end

    # Gets the pooling type used for embeddings
    #
    # Returns:
    # - The pooling type as a PoolingType enum
    def pooling_type : LibLlama::LlamaPoolingType
      with_native_handle { |handle| LibLlama.llama_pooling_type(handle) }
    end

    # Gets embeddings for the latest output token.
    #
    # Internally this uses the index-based embeddings API.
    #
    # Returns:
    # - An array of embeddings, or nil if embeddings are not available
    #
    # Raises:
    # - Llama::Context::Error if embeddings mode is not enabled
    def embeddings : Array(Float32)?
      get_embeddings_ith(-1)
    end

    # Gets the embeddings for a specific token
    #
    # Parameters:
    # - i: The token index (negative indices can be used to access in reverse order)
    #
    # Returns:
    # - An array of embedding values, or nil if not available
    #
    # Raises:
    # - Llama::Context::Error if embeddings mode is not enabled
    def get_embeddings_ith(i : Int32) : Array(Float32)?
      with_native_handle do |handle|
        ptr = LibLlama.llama_get_embeddings_ith(handle, i)
        ptr.null? ? nil : Array(Float32).new(@model.n_embd_out) { |j| ptr[j] }
      end
    end

    # Gets the embeddings for a specific sequence
    #
    # Parameters:
    # - seq_id: The sequence ID
    #
    # Returns:
    # - An array of embedding values, or nil if not available
    #
    # Raises:
    # - Llama::Context::Error if embeddings mode is not enabled
    def get_embeddings_seq(seq_id : Int32) : Array(Float32)?
      with_native_handle do |handle|
        ptr = LibLlama.llama_get_embeddings_seq(handle, seq_id)
        return if ptr.null?

        pooling = LibLlama.llama_pooling_type(handle)
        Array(Float32).new(@model.sequence_embedding_dimension(pooling)) { |i| ptr[i] }
      end
    end

    # Applies the chat template to the given messages and returns the formatted prompt.
    #
    # Parameters:
    # - messages: Array of ChatMessage (user/assistant/system)
    # - add_assistant: Whether to add assistant role (default: true)
    # - template: Optional template string (default: model's template)
    #
    # Returns:
    # - The formatted prompt string.
    def apply_chat_template(messages : Array(ChatMessage), add_assistant : Bool = true, template : String? = nil) : String
      tmpl = template || @model.chat_template || ""
      Llama.apply_chat_template(tmpl, messages, add_assistant)
    end

    @handle : LibLlama::LlamaContext*
    @model : Model
    @registered_context : Bool

    # :nodoc:
    def clone
      raise NotImplementedError.new("clone is not supported for #{self.class}")
    end

    # :nodoc:
    def dup
      raise NotImplementedError.new("dup is not supported for #{self.class}")
    end
  end
end
