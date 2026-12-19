require "./batch/error"

module Llama
  private lib BatchAllocator
    fun calloc(count : LibC::SizeT, size : LibC::SizeT) : Void*
  end

  # Wrapper for the llama_batch structure
  # Provides methods for managing batches of tokens for efficient processing
  class Batch
    include NativeResource

    private class Access
      getter mutex = Mutex.new
      property? busy = false
    end

    # Creates a new Batch instance with the specified parameters
    #
    # Parameters:
    # - n_tokens: Maximum number of tokens this batch can hold
    # - embd: Embedding dimension (0 for token-based batch, >0 for embedding-based batch)
    # - n_seq_max: Maximum number of sequence IDs per token (default: 8)
    # Raises:
    # - ArgumentError if parameters are invalid
    # - Llama::Batch::Error if the batch cannot be created
    def initialize(n_tokens : Int32, embd : Int32 = 0, n_seq_max : Int32 = 8)
      @closed = false
      if n_tokens <= 0
        raise ArgumentError.new("n_tokens must be positive")
      end

      if embd < 0
        raise ArgumentError.new("embd must be non-negative")
      end

      if n_tokens.to_i64 * embd.to_i64 > Int32::MAX
        raise ArgumentError.new("batch embedding storage is too large")
      end

      if n_seq_max <= 0
        raise ArgumentError.new("n_seq_max must be positive")
      end

      @n_seq_max = n_seq_max
      @embedding_dimension = embd > 0 ? embd : nil
      @handle = allocate_batch(n_tokens, embd, n_seq_max)
      @owned = true
    end

    # Creates a new Batch instance from a raw llama_batch structure
    #
    # The caller guarantees the lifetime and capacities of the native buffers.
    # Supply n_seq_max to enable mutation. Use Batch#borrow for Crystal-owned
    # buffers. Set owned only to transfer exclusive llama_batch_free ownership.
    def initialize(
      @handle : LibLlama::LlamaBatch,
      owned = false,
      @n_seq_max : Int32? = nil,
      @embedding_dimension : Int32? = nil,
    )
      @closed = false
      @owned = false
      if capacity = @n_seq_max
        raise ArgumentError.new("n_seq_max must be positive") if capacity <= 0
      end
      if dimension = @embedding_dimension
        raise ArgumentError.new("embedding_dimension must be positive") if dimension <= 0
        if unsafe_handle!.n_tokens.to_i64 * dimension.to_i64 > Int32::MAX
          raise ArgumentError.new("batch embedding storage is too large")
        end
      end
      if unsafe_handle!.n_tokens < 0
        error_msg = Llama.format_error(
          "Invalid batch handle",
          -3, # Batch processing error
          "n_tokens: #{unsafe_handle!.n_tokens}"
        )
        raise Batch::Error.new(error_msg)
      end
      @owned = owned
    end

    # Creates a non-owning view that shares this batch's lifetime and capacities.
    def borrow : Batch
      Batch.new(self)
    end

    # Creates a batch and closes it when the block exits.
    def self.open(n_tokens : Int32, embd : Int32 = 0, n_seq_max : Int32 = 8, & : Batch -> T) : T forall T
      batch = new(n_tokens, embd, n_seq_max)
      yield batch
    ensure
      batch.try(&.close)
    end

    # :nodoc:
    def initialize(owner : Batch)
      @handle = owner.with_native_handle { |handle| handle }
      @n_seq_max = owner.n_seq_max
      @embedding_dimension = owner.embedding_dimension
      @access = owner.access
      @owner = owner
      @owned = false
      @closed = false
    end

    # Creates a new Batch for a single sequence of tokens.
    # Prefer `from_tokens` for new code.
    #
    # Parameters:
    # - tokens: Array of token IDs
    #
    # Returns:
    # - A new Batch instance
    #
    # Raises:
    # - Llama::Batch::Error if the batch cannot be created
    @[Deprecated("Use Batch.from_tokens instead.")]
    def self.get_one(tokens : Array(Int32)) : Batch
      if tokens.empty?
        raise ArgumentError.new("Tokens array cannot be empty")
      end

      from_tokens(tokens)
    end

    # Returns the number of tokens in this batch
    def n_tokens : Int32
      with_native_handle(&.n_tokens)
    end

    # Adds multiple tokens to the batch
    #
    # Parameters:
    # - tokens: Array of token IDs to add
    # - pos_offset: Position offset for the tokens (default: 0)
    # - seq_ids: Sequence IDs for all tokens (default: [0])
    # - compute_logits: Whether to compute logits for all tokens (default: true)
    #
    # Raises:
    # - ArgumentError if tokens array is empty
    # - IndexError if the batch doesn't have enough space
    # - Llama::Batch::Error if memory allocation fails
    def add_tokens(tokens : Array(Int32), pos_offset : Int32 = 0, seq_ids : Array(Int32)? = nil, compute_logits : Bool = true)
      if tokens.empty?
        raise ArgumentError.new("Tokens array cannot be empty")
      end

      if tokens.size > unsafe_handle!.n_tokens
        raise IndexError.new("Batch size (#{unsafe_handle!.n_tokens}) is too small for #{tokens.size} tokens")
      end

      tokens.each_with_index do |token, i|
        set_token(i, token, pos_offset + i, seq_ids, compute_logits)
      end
    end

    # Sets a token at the specified index
    #
    # Parameters:
    # - i: Index in the batch
    # - token: Token ID to set
    # - pos: Position of the token in the sequence (nil for auto-position)
    # - seq_ids: Sequence IDs (nil for default sequence 0)
    # - logits: Whether to compute logits for this token (nil for default)
    #
    # Raises:
    # - IndexError if the index is out of bounds
    # - Llama::Batch::Error if memory allocation fails
    def set_token(i : Int32, token : Int32, pos : Int32? = nil, seq_ids : Array(Int32)? = nil, logits : Bool? = nil)
      with_native_handle do |handle|
        validate_index!(handle, i)
        raise ArgumentError.new("Batch is not token-based") if handle.token.null?
        flag = set_row_metadata(handle, i, pos, seq_ids, logits)
        handle.token[i] = token
        flag
      end
    end

    # Sets an embedding at the specified index
    #
    # Parameters:
    # - i: Index in the batch
    # - embedding: Array of embedding values
    # - pos: Position of the embedding in the sequence (nil for auto-position)
    # - seq_ids: Sequence IDs (nil for default sequence 0)
    # - logits: Whether to compute logits for this embedding (nil for default)
    #
    # Raises:
    # - IndexError if the index is out of bounds
    # - ArgumentError if the batch is not embedding-based
    # - Llama::Batch::Error if memory allocation fails
    def set_embedding(i : Int32, embedding : Array(Float32), pos : Int32? = nil, seq_ids : Array(Int32)? = nil, logits : Bool? = nil)
      with_native_handle do |handle|
        validate_index!(handle, i)
        raise ArgumentError.new("Batch is not embedding-based") if handle.embd.null?
        dimension = @embedding_dimension
        raise ArgumentError.new("Embedding dimension is unknown for this borrowed batch") unless dimension
        if embedding.size != dimension
          raise ArgumentError.new("Embedding size must equal the allocated dimension (expected #{dimension}, got #{embedding.size})")
        end

        flag = set_row_metadata(handle, i, pos, seq_ids, logits)
        (handle.embd + i.to_i64 * dimension).copy_from(embedding.to_unsafe, dimension)
        flag
      end
    end

    # Factory methods for common batch creation patterns

    # Creates a batch for a sequence of tokens with optional parameters
    #
    # Parameters:
    # - tokens: Array of token IDs
    # - compute_logits_for_last: Whether to compute logits only for the last token
    # - seq_ids: Sequence IDs to use for all tokens (default: nil)
    # - n_seq_max: Maximum number of sequence IDs per token (default: 8)
    #
    # Returns:
    # - A new Batch instance configured with the provided tokens
    #
    # Raises:
    # - ArgumentError if tokens array is empty
    # - Llama::Batch::Error if batch creation fails
    def self.from_tokens(tokens : Array(Int32), compute_logits_for_last : Bool = true, seq_ids : Array(Int32)? = nil, n_seq_max : Int32 = 8) : Batch
      if tokens.empty?
        raise ArgumentError.new("Tokens array cannot be empty")
      end

      batch = nil.as(Batch?)
      begin
        batch = Batch.new(tokens.size, 0, n_seq_max)
        batch.with_native_handle do |handle|
          handle.token.copy_from(tokens.to_unsafe, tokens.size)
          tokens.size.times do |i|
            batch.set_row_metadata(handle, i, i, seq_ids, !compute_logits_for_last || i == tokens.size - 1)
          end
        end

        batch
      rescue ex : Batch::Error | ArgumentError | IndexError
        batch.try(&.close)
        raise ex
      rescue ex
        batch.try(&.close)
        error_msg = Llama.format_error(
          "Failed to create batch for tokens",
          -3, # Batch processing error
          "tokens size: #{tokens.size}, error: #{ex.message}"
        )
        raise Batch::Error.new(error_msg)
      end
    end

    # Creates a batch for embeddings with optional parameters
    #
    # Parameters:
    # - embeddings: Array of embedding vectors
    # - seq_ids: Sequence IDs to use for all embeddings (default: nil)
    # - n_seq_max: Maximum number of sequence IDs per token (default: 8)
    #
    # Returns:
    # - A new Batch instance configured with the provided embeddings
    #
    # Raises:
    # - ArgumentError if embeddings array is empty or contains empty embeddings
    # - Llama::Batch::Error if batch creation fails
    def self.for_embeddings(embeddings : Array(Array(Float32)), seq_ids : Array(Int32)? = nil, n_seq_max : Int32 = 8) : Batch
      if embeddings.empty?
        raise ArgumentError.new("Embeddings array cannot be empty")
      end

      if embeddings.first.empty?
        raise ArgumentError.new("Embedding vectors cannot be empty")
      end

      batch = nil.as(Batch?)
      begin
        embd_size = embeddings.first.size
        batch = Batch.new(embeddings.size, embd_size, n_seq_max)

        embeddings.each_with_index do |embedding, i|
          if embedding.size != embd_size
            error_msg = Llama.format_error(
              "Inconsistent embedding dimensions",
              nil,
              "expected: #{embd_size}, got: #{embedding.size} at index #{i}"
            )
            raise Batch::Error.new(error_msg)
          end

          batch.set_embedding(i, embedding, i, seq_ids)
        end

        batch
      rescue ex : Batch::Error | ArgumentError | IndexError
        batch.try(&.close)
        raise ex
      rescue ex
        batch.try(&.close)
        error_msg = Llama.format_error(
          "Failed to create batch for embeddings",
          -3, # Batch processing error
          "embeddings size: #{embeddings.size}, embd_size: #{embeddings.first.size}, error: #{ex.message}"
        )
        raise Batch::Error.new(error_msg)
      end
    end

    # Returns the native batch value and its borrowed pointers.
    # The caller must synchronize their use with close.
    def to_unsafe
      @handle
    end

    private def allocate_batch(n_tokens : Int32, embd : Int32, n_seq_max : Int32) : LibLlama::LlamaBatch
      batch = LibLlama::LlamaBatch.new(n_tokens: n_tokens)
      begin
        if embd > 0
          batch.embd = allocate_buffer(Float32, n_tokens.to_i64 * embd)
        else
          batch.token = allocate_buffer(LibLlama::LlamaToken, n_tokens)
        end
        batch.pos = allocate_buffer(LibLlama::LlamaPos, n_tokens)
        batch.n_seq_id = allocate_buffer(Int32, n_tokens)
        batch.logits = allocate_buffer(Int8, n_tokens)
        # A zeroed table keeps the null terminator valid if allocating a row fails.
        batch.seq_id = allocate_buffer(Pointer(LibLlama::LlamaSeqId), n_tokens.to_i64 + 1)
        n_tokens.times { |i| batch.seq_id[i] = allocate_buffer(LibLlama::LlamaSeqId, n_seq_max) }
        batch
      rescue ex
        LibLlama.llama_batch_free(batch)
        raise ex
      end
    end

    private def allocate_buffer(type : T.class, count : Int) : T* forall T
      buffer = BatchAllocator.calloc(count, sizeof(T)).as(T*)
      raise Batch::Error.new("Failed to allocate batch storage") if buffer.null?
      buffer
    end

    private def validate_index!(handle : LibLlama::LlamaBatch, i : Int32) : Nil
      if i < 0 || i >= handle.n_tokens
        raise IndexError.new("Index out of bounds: #{i} (valid range: 0..#{handle.n_tokens - 1})")
      end
    end

    protected def set_row_metadata(handle : LibLlama::LlamaBatch, i : Int32, pos : Int32?, seq_ids : Array(Int32)?, logits : Bool?) : Int8?
      capacity = @n_seq_max
      raise ArgumentError.new("Sequence capacity is unknown for this raw batch") unless capacity
      row = writable_sequence_row!(handle, i, logits)
      seq_ids = nil if seq_ids.try(&.empty?)
      count = seq_ids ? Math.min(seq_ids.size, capacity) : 1
      handle.pos[i] = pos || i
      handle.n_seq_id[i] = count

      if seq_ids
        count.times { |j| row[j] = seq_ids[j] }
      else
        row[0] = 0
      end

      handle.logits[i] = logits ? 1_i8 : 0_i8 unless logits.nil?
    end

    private def writable_sequence_row!(handle : LibLlama::LlamaBatch, i : Int32, logits : Bool?) : LibLlama::LlamaSeqId*
      if handle.pos.null? || handle.n_seq_id.null? || handle.seq_id.null? || (!logits.nil? && handle.logits.null?)
        raise Batch::Error.new("Missing batch storage for row metadata")
      end
      row = handle.seq_id[i]
      raise Batch::Error.new("Sequence ID pointer is null at index #{i}") if row.null?
      row
    end

    # Returns whether this wrapper has been closed.
    def closed? : Bool
      @closed || (@owner.try(&.closed?) || false)
    end

    # Returns a checked batch value. The pointers borrow the batch's lifetime.
    # :nodoc:
    def unsafe_handle! : LibLlama::LlamaBatch
      ensure_open!
      @handle
    end

    # Holds the batch and any owner open while using the batch value.
    # :nodoc:
    def with_native_handle(& : LibLlama::LlamaBatch -> T) : T forall T
      handle = @access.mutex.synchronize do
        handle_value = unsafe_handle!
        raise BusyError.new(self.class.to_s) if @access.busy?
        @access.busy = true
        handle_value
      end
      begin
        yield handle
      ensure
        @access.mutex.synchronize { @access.busy = false }
      end
    end

    # Releases the underlying C resources for an owned batch.
    #
    # Calling this method multiple times is safe. Non-owned batches are left
    # untouched.
    def free : Nil
      close
    end

    # Releases native storage for an owned batch and closes this wrapper.
    def close : Nil
      @access.mutex.synchronize do
        return if @closed
        raise BusyError.new(self.class.to_s) if @access.busy?
        if @owned
          LibLlama.llama_batch_free(@handle)
          @owned = false
        end
        @handle = LibLlama::LlamaBatch.new
        @closed = true
        @owner = nil
      end
    end

    # Frees the resources associated with this batch
    def finalize
      free
    end

    @handle : LibLlama::LlamaBatch
    @owned : Bool
    @closed : Bool
    @owner : Batch? = nil

    # :nodoc:
    getter n_seq_max : Int32?
    protected getter embedding_dimension : Int32?
    protected getter access : Access = Access.new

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
