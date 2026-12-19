require "./model/error"
require "digest/sha256"

module Llama
  # Controls whether model tensors marked for lazy reading are loaded on demand.
  alias LazyMode = LibLlama::LlamaLazyMode

  # Wrapper for the llama_model structure
  class Model
    include NativeResource

    private MAX_NATIVE_STRING_BYTES = 64 * 1024 * 1024

    private enum LifecycleState
      Open
      Closing
      Closed
    end

    # Single-use permission to construct a native child from this model.
    # :nodoc:
    class ChildCreationLease
      getter model : Model
      getter handle : LibLlama::LlamaModel*
      getter? active : Bool

      def initialize(@model : Model, @handle : LibLlama::LlamaModel*)
        @active = true
      end

      def consume! : Nil
        raise Error.new("model child-creation lease was already released") unless @active
        @active = false
      end
    end

    # Creates a new Model instance by loading a model from a file.
    #
    # Parameters:
    # - path: Path to the model file (.gguf format).
    # - n_gpu_layers: Number of layers to store in VRAM (default: 0). If 0, all layers are loaded to the CPU.
    # - use_mmap: Use mmap if possible (default: true). Reduces memory usage.
    # - use_mlock: Force the system to keep the model in RAM (default: false). May improve performance but increases memory usage.
    # - vocab_only: Only load the vocabulary, no weights (default: false). Useful for inspecting the vocabulary.
    # - lazy_mode: Controls on-demand loading of eligible tensors (default: LazyMode::AUTO).
    #
    # Raises:
    # - Llama::Model::Error if the model cannot be loaded.
    def initialize(
      path : String,
      n_gpu_layers : Int32 = 0,
      use_mmap : Bool = true,
      use_mlock : Bool = false,
      vocab_only : Bool = false,
      lazy_mode : LazyMode = LazyMode::AUTO,
      check_tensors : Bool = false,
    )
      @children_mutex = Mutex.new
      @lifecycle_state = LifecycleState::Open
      @child_creation_count = 0
      @active_operation_count = 0
      # Children already keep their model alive. Weak entries avoid creating a
      # finalizable Model <-> child cycle (Boehm GC reports and skips such
      # cycles), while still letting explicit Model#close find every live child.
      @contexts = [] of WeakRef(Context)
      @adapters_lora = [] of WeakRef(AdapterLora)
      @handle = Pointer(LibLlama::LlamaModel).null

      Llama.acquire_model_slot
      begin
        params = LibLlama.llama_model_default_params
        params.n_gpu_layers = n_gpu_layers
        params.load_mode = if use_mmap
                             use_mlock ? LibLlama::LlamaLoadMode::MMAP_MLOCK : LibLlama::LlamaLoadMode::MMAP
                           else
                             use_mlock ? LibLlama::LlamaLoadMode::MLOCK : LibLlama::LlamaLoadMode::NONE
                           end
        params.vocab_only = vocab_only
        params.lazy_mode = lazy_mode
        params.check_tensors = check_tensors

        @handle = LibLlama.llama_model_load_from_file(path, params)
        if @handle.null?
          error_msg = Llama.format_error(
            "Failed to load model",
            -5, # Model loading error
            "path: #{path}, n_gpu_layers: #{n_gpu_layers}, use_mmap: #{use_mmap}, use_mlock: #{use_mlock}, vocab_only: #{vocab_only}, lazy_mode: #{lazy_mode}"
          )
          raise Model::Error.new(error_msg)
        end
      rescue ex
        Llama.unregister_model
        raise ex
      end
    end

    def initialize(path : String, options : ModelOptions)
      initialize(
        path,
        options.gpu_layers,
        options.use_mmap,
        options.use_mlock,
        options.vocab_only,
        options.lazy_mode,
        options.check_tensors
      )
    end

    # Loads a model and yields it to the block.
    #
    # The model is freed when the block returns, so the resources are
    # released deterministically without calling `#free` manually.
    #
    # Parameters:
    # - path: Path to the model file (.gguf format).
    # - All other parameters are the same as `#initialize`.
    #
    # Returns:
    # - The value of the block
    #
    # Raises:
    # - Llama::Model::Error if the model cannot be loaded.
    def self.open(
      path : String,
      n_gpu_layers : Int32 = 0,
      use_mmap : Bool = true,
      use_mlock : Bool = false,
      vocab_only : Bool = false,
      lazy_mode : LazyMode = LazyMode::AUTO,
      check_tensors : Bool = false,
      & : self -> _
    )
      model = new(path, n_gpu_layers, use_mmap, use_mlock, vocab_only, lazy_mode, check_tensors)
      yield model
    ensure
      model.try(&.free)
    end

    def self.open(path : String, options : ModelOptions, & : self -> _)
      model = new(path, options)
      yield model
    ensure
      model.try(&.close)
    end

    # Gets the default chat template for this model
    #
    # Parameters:
    # - name: Optional template name (nil for default)
    #
    # Returns:
    # - The chat template string, or nil if not available
    def chat_template(name : String? = nil) : String?
      with_native_handle do |handle|
        ptr = LibLlama.llama_model_chat_template(handle, name.nil? ? nil : name.to_unsafe)
        ptr.null? ? nil : String.new(ptr)
      end
    end

    # Returns the vocabulary associated with this model
    def vocab : Vocab
      vocab_ptr = with_native_handle { |handle| LibLlama.llama_model_get_vocab(handle) }
      if vocab_ptr.null?
        error_msg = Llama.format_error(
          "Failed to get vocabulary",
          -5, # Model error
          "model may be corrupted"
        )
        raise Model::Error.new(error_msg)
      end
      Vocab.new(vocab_ptr, self)
    end

    # Returns the number of parameters in the model
    def n_params : UInt64
      with_native_handle { |handle| LibLlama.llama_model_n_params(handle) }
    end

    # Returns the number of embedding dimensions in the model
    def n_embd : Int32
      with_native_handle { |handle| LibLlama.llama_model_n_embd(handle) }
    end

    # Returns the input embedding dimension used by the model
    def n_embd_inp : Int32
      with_native_handle { |handle| LibLlama.llama_model_n_embd_inp(handle) }
    end

    # Returns the output embedding dimension used by the model
    def n_embd_out : Int32
      with_native_handle { |handle| LibLlama.llama_model_n_embd_out(handle) }
    end

    # Returns the number of layers in the model
    def n_layer : Int32
      with_native_handle { |handle| LibLlama.llama_model_n_layer(handle) }
    end

    # Returns the number of next-token-prediction layers in the model.
    def n_layer_nextn : Int32
      with_native_handle { |handle| LibLlama.llama_model_n_layer_nextn(handle) }
    end

    # Returns the model file's quantization type.
    def ftype : LibLlama::LlamaFtype
      with_native_handle { |handle| LibLlama.llama_model_ftype(handle) }
    end

    # Returns the number of attention heads in the model
    def n_head : Int32
      with_native_handle { |handle| LibLlama.llama_model_n_head(handle) }
    end

    # Returns whether the model contains an encoder
    def has_encoder? : Bool
      with_native_handle { |handle| LibLlama.llama_model_has_encoder(handle) }
    end

    # Returns whether the model contains a decoder
    def has_decoder? : Bool
      with_native_handle { |handle| LibLlama.llama_model_has_decoder(handle) }
    end

    # Returns whether the model is recurrent (like Mamba, RWKV, etc.)
    def recurrent? : Bool
      with_native_handle { |handle| LibLlama.llama_model_is_recurrent(handle) }
    end

    # Returns whether the model is a hybrid (e.g., Jamba, Granite, etc.)
    def hybrid? : Bool
      with_native_handle { |handle| LibLlama.llama_model_is_hybrid(handle) }
    end

    # Returns whether the model is diffusion-based (e.g., LLaDA, Dream, etc.)
    def diffusion? : Bool
      with_native_handle { |handle| LibLlama.llama_model_is_diffusion(handle) }
    end

    # Returns the number of SWA (sliding window attention) layers in the model
    def n_swa : Int32
      with_native_handle { |handle| LibLlama.llama_model_n_swa(handle) }
    end

    # Returns the model's RoPE frequency scaling factor
    def rope_freq_scale_train : Float32
      with_native_handle { |handle| LibLlama.llama_model_rope_freq_scale_train(handle) }
    end

    # Returns the token that must be provided to the decoder to start generating output
    # For encoder-decoder models, returns the decoder start token
    # For other models, returns -1
    def decoder_start_token : Int32
      with_native_handle { |handle| LibLlama.llama_model_decoder_start_token(handle) }
    end

    # Returns the number of scores in a rank-pooled output.
    def n_cls_out : UInt32
      with_native_handle { |handle| LibLlama.llama_model_n_cls_out(handle) }
    end

    # The native RANK pooling buffer contains classifier scores per sequence.
    # :nodoc:
    def sequence_embedding_dimension(pooling : LibLlama::LlamaPoolingType) : Int32
      pooling.rank? ? n_cls_out.to_i : n_embd_out
    end

    # Returns the classifier label by index
    #
    # Parameters:
    # - i: Index of the classifier output (must be < n_cls_out)
    #
    # Returns:
    # - The classifier label, or nil if index is out of bounds or no label is provided
    def cls_label(i : UInt32) : String?
      with_native_handle do |handle|
        ptr = LibLlama.llama_model_cls_label(handle, i)
        ptr.null? ? nil : String.new(ptr)
      end
    end

    # Returns whether this model is a classifier model
    #
    # Returns:
    # - true if the model has classifier outputs, false otherwise
    def classifier? : Bool
      n_cls_out > 0
    end

    # Creates a new Context for this model
    #
    # This method delegates to Context.new, passing self as the model parameter
    # and forwarding all other arguments.
    #
    # Returns:
    # - A new Context instance
    #
    # Raises:
    # - Llama::Context::Error if the context cannot be created
    def context(*args, **options) : Context
      ensure_open!
      Context.new(self, *args, **options)
    end

    # Creates a new Context for this model and yields it to the block.
    #
    # The context is freed when the block returns, so the resources are
    # released deterministically without calling `Context#free` manually.
    #
    # Returns:
    # - The value of the block
    #
    # Raises:
    # - Llama::Context::Error if the context cannot be created
    def context(*args, **options, & : Context -> _)
      ensure_open!
      ctx = Context.new(self, *args, **options)
      yield ctx
    ensure
      ctx.try(&.free)
    end

    # Creates a reusable high-level generation session.
    def session(options : ContextOptions = ContextOptions.new) : Session
      lease = begin_child_creation!
      begin
        Session.new(self, options)
      ensure
        cancel_child_creation!(lease)
      end
    end

    def session(options : ContextOptions = ContextOptions.new, & : Session -> _)
      value = session(options)
      yield value
    ensure
      value.try(&.close)
    end

    def chat(system : String? = nil, template : String? = nil, context_options : ContextOptions = ContextOptions.new) : Chat
      lease = begin_child_creation!
      begin
        Chat.new(self, system, template, context_options)
      ensure
        cancel_child_creation!(lease)
      end
    end

    def chat(system : String? = nil, template : String? = nil, context_options : ContextOptions = ContextOptions.new, & : Chat -> _)
      value = chat(system, template, context_options)
      yield value
    ensure
      value.try(&.close)
    end

    # Creates a dedicated high-level embedding context.
    def embedder(
      pooling : Pooling = Pooling::Mean,
      context_options : ContextOptions = ContextOptions.new,
      max_sequences : UInt32 = 8_u32,
    ) : Embedder
      lease = begin_child_creation!
      begin
        Embedder.new(self, pooling, max_sequences, context_options)
      ensure
        cancel_child_creation!(lease)
      end
    end

    def embedder(
      pooling : Pooling = Pooling::Mean,
      context_options : ContextOptions = ContextOptions.new,
      max_sequences : UInt32 = 8_u32,
      & : Embedder -> _
    )
      value = embedder(pooling, context_options, max_sequences)
      yield value
    ensure
      value.try(&.close)
    end

    # Returns the raw pointer to the underlying llama_model structure
    def to_unsafe
      @handle
    end

    # Returns whether the native model has been released.
    def closed? : Bool
      @handle.null?
    end

    # Returns a checked native handle for internal wrapper use.
    # :nodoc:
    def unsafe_handle! : LibLlama::LlamaModel*
      ensure_open!
      @handle
    end

    # Keeps the native model alive for the duration of the block.
    # :nodoc:
    def with_native_handle(& : LibLlama::LlamaModel* -> T) : T forall T
      begin_operation!
      begin
        yield @handle
      ensure
        end_operation!
      end
    end

    # Reserves permission to use the model pointer while constructing a child.
    # :nodoc:
    def begin_child_creation! : ChildCreationLease
      @children_mutex.synchronize do
        raise ClosedError.new(self.class.to_s) if !@lifecycle_state.open? || @handle.null?
        lease = ChildCreationLease.new(self, @handle)
        @child_creation_count += 1
        lease
      end
    end

    # Atomically registers a constructed child and releases its reservation.
    # :nodoc:
    def commit_child_creation!(lease : ChildCreationLease, child : Context | AdapterLora) : Nil
      @children_mutex.synchronize do
        validate_child_lease!(lease)
        raise Error.new("no model child-creation reservation") if @child_creation_count <= 0
        raise BusyError.new(self.class.to_s) unless @lifecycle_state.open?
        register_child_locked(child)
        lease.consume!
        @child_creation_count -= 1
      end
    end

    # :nodoc:
    def cancel_child_creation!(lease : ChildCreationLease) : Nil
      @children_mutex.synchronize do
        validate_child_lease!(lease)
        raise Error.new("no model child-creation reservation") if @child_creation_count <= 0
        lease.consume!
        @child_creation_count -= 1
      end
    end

    # Makes high-level context activity visible to Model#close.
    # :nodoc:
    def begin_operation! : Nil
      @children_mutex.synchronize do
        raise ClosedError.new(self.class.to_s) if !@lifecycle_state.open? || @handle.null?
        @active_operation_count += 1
      end
    end

    # :nodoc:
    def end_operation! : Nil
      @children_mutex.synchronize do
        @active_operation_count -= 1 if @active_operation_count > 0
      end
    end

    # Registers a native context owned by this model.
    # :nodoc:
    def register_child(context : Context) : Nil
      @children_mutex.synchronize do
        ensure_open!
        register_child_locked(context)
      end
    end

    # Registers a native LoRA adapter owned by this model.
    # :nodoc:
    def register_child(adapter : AdapterLora) : Nil
      @children_mutex.synchronize do
        ensure_open!
        register_child_locked(adapter)
      end
    end

    # Removes a closed child from the ownership registry.
    # :nodoc:
    def unregister_child(child : Context | AdapterLora) : Nil
      @children_mutex.synchronize do
        case child
        when Context
          @contexts.reject! { |ref| value = ref.value; value.nil? || value.same?(child) }
        when AdapterLora
          @adapters_lora.reject! { |ref| value = ref.value; value.nil? || value.same?(child) }
        end
      end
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

    # Closes child contexts, then adapters, before releasing the model.
    def close : Nil
      contexts = [] of Context
      adapters = [] of AdapterLora
      closing_started = false

      @children_mutex.synchronize do
        return if @lifecycle_state.closed?
        raise BusyError.new(self.class.to_s) if @lifecycle_state.closing?
        if @child_creation_count > 0 || @active_operation_count > 0
          raise BusyError.new(self.class.to_s)
        end
        contexts = @contexts.compact_map(&.value)
        adapters = @adapters_lora.compact_map(&.value)
        # Closing prevents a context operation that is between setting its
        # local running flag and registering with the model from proceeding.
        # Do not inspect Context#busy? while holding this mutex: Context#close
        # unregisters itself while holding its operation mutex, so taking the
        # locks in the opposite order here would permit a close/close deadlock.
        @lifecycle_state = LifecycleState::Closing
        closing_started = true
      end

      contexts.each(&.close)
      adapters.each(&.close)
      cleanup
      @children_mutex.synchronize { @lifecycle_state = LifecycleState::Closed }
    rescue ex
      if closing_started
        @children_mutex.synchronize do
          @lifecycle_state = @handle.null? ? LifecycleState::Closed : LifecycleState::Open
        end
      end
      raise ex
    end

    private def cleanup
      if @handle && !@handle.null?
        LibLlama.llama_model_free(unsafe_handle!)
        @handle = Pointer(LibLlama::LlamaModel).null
        Llama.unregister_model
      end
    end

    private def register_child_locked(child : Context) : Nil
      unless @contexts.any?(&.value.try(&.same?(child)))
        @contexts << WeakRef(Context).new(child)
      end
    end

    private def validate_child_lease!(lease : ChildCreationLease) : Nil
      unless lease.model.same?(self) && lease.active?
        raise Error.new("invalid model child-creation lease")
      end
    end

    private def register_child_locked(child : AdapterLora) : Nil
      unless @adapters_lora.any?(&.value.try(&.same?(child)))
        @adapters_lora << WeakRef(AdapterLora).new(child)
      end
    end

    # Frees the resources associated with this model
    def finalize
      close
    rescue
      # Finalizers are a best-effort fallback and must never raise.
    end

    # ===== MODEL METADATA METHODS =====

    # Gets a metadata value as a string by key name
    #
    # Parameters:
    # - key: The metadata key to look up
    #
    # Returns:
    # - The metadata value as a string, or nil if not found
    def metadata_value(key : String) : String?
      read_native_string do |handle, buf, buf_size|
        LibLlama.llama_model_meta_val_str(handle, key, buf, buf_size)
      end
    end

    # Gets the number of metadata key/value pairs
    #
    # Returns:
    # - The number of metadata entries
    def metadata_count : Int32
      with_native_handle { |handle| LibLlama.llama_model_meta_count(handle) }
    end

    # Gets a metadata key name by index
    #
    # Parameters:
    # - i: The index of the metadata entry
    #
    # Returns:
    # - The key name, or nil if the index is out of bounds
    def metadata_key_at(i : Int32) : String?
      read_native_string do |handle, buf, buf_size|
        LibLlama.llama_model_meta_key_by_index(handle, i, buf, buf_size)
      end
    end

    # Gets a metadata value as a string by index
    #
    # Parameters:
    # - i: The index of the metadata entry
    #
    # Returns:
    # - The value as a string, or nil if the index is out of bounds
    def metadata_value_at(i : Int32) : String?
      read_native_string do |handle, buf, buf_size|
        LibLlama.llama_model_meta_val_str_by_index(handle, i, buf, buf_size)
      end
    end

    # Gets a string describing the model type
    #
    # Returns:
    # - A description of the model
    def description : String
      read_native_string { |handle, buf, buf_size| LibLlama.llama_model_desc(handle, buf, buf_size) } || "Unknown model"
    end

    # Native metadata functions report the required byte length even when the
    # supplied buffer is too small. Always reserve one additional byte for the
    # terminating NUL mandated by llama.h and retry with the reported size.
    private def read_native_string(initial_capacity : Int32 = 256, & : LibLlama::LlamaModel*, LibC::Char*, LibC::SizeT -> Int32) : String?
      capacity = initial_capacity

      with_native_handle do |handle|
        loop do
          buf = Pointer(LibC::Char).malloc(capacity)
          length = yield handle, buf, LibC::SizeT.new(capacity)
          return if length < 0
          return String.new(buf, length) if length < capacity

          if length >= MAX_NATIVE_STRING_BYTES
            raise Model::Error.new("Native model string exceeds the safety limit")
          end

          capacity = length + 1
        end
      end
    end

    # Returns the total size of all the tensors in the model in bytes
    #
    # Returns:
    # - The total size of all tensors in the model (in bytes)
    def model_size : UInt64
      with_native_handle { |handle| LibLlama.llama_model_size(handle) }
    end

    # Gets all metadata as a hash
    #
    # Returns:
    # - A hash mapping metadata keys to values
    def metadata : Hash(String, String)
      result = {} of String => String
      count = metadata_count

      count.times do |i|
        key = metadata_key_at(i)
        val = metadata_value_at(i)

        if key && val
          result[key] = val
        end
      end

      result
    end

    # Stable fingerprint of model structure and serialized GGUF metadata.
    # It validates wrapper snapshots; it is not intended as a file checksum.
    def fingerprint : String
      digest = Digest::SHA256.new
      digest.update("#{n_params}\0#{model_size}\0#{n_embd_inp}\0#{n_embd_out}\0#{n_layer}\0")
      values = metadata
      values.keys.sort!.each do |key|
        digest.update(key)
        digest.update("\0")
        digest.update(values[key])
        digest.update("\0")
      end
      digest.final.hexstring
    end

    @handle : LibLlama::LlamaModel*
    @children_mutex : Mutex
    @contexts : Array(WeakRef(Context))
    @adapters_lora : Array(WeakRef(AdapterLora))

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
