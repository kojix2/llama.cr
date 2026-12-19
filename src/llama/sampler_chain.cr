module Llama
  # SamplerChain: manages a chain of samplers, but is not itself a Sampler::Base.
  # Ownership and lifecycle are managed internally.
  class SamplerChain
    include NativeResource

    # Creates a new SamplerChain with optional parameters
    #
    # Parameters:
    # - no_perf: Whether to disable performance counters (default: false)
    #
    # Raises:
    # - Llama::Error if the sampler chain cannot be created
    def initialize(no_perf : Bool = false)
      params = LibLlama.llama_sampler_chain_default_params
      params.no_perf = no_perf
      @handle = LibLlama.llama_sampler_chain_init(params)
      raise Error.new("Failed to create sampler chain") if @handle.null?
    end

    # Creates a new SamplerChain, yields it to the block, and frees it
    # when the block returns.
    #
    # The resources are released deterministically without calling
    # `#free` manually.
    #
    # Parameters:
    # - no_perf: Whether to disable performance counters (default: false)
    #
    # Returns:
    # - The value of the block
    #
    # Raises:
    # - Llama::Error if the sampler chain cannot be created
    def self.open(no_perf : Bool = false, & : self -> _)
      chain = new(no_perf)
      yield chain
    ensure
      chain.try(&.free)
    end

    # Adds a sampler to the chain
    #
    # Parameters:
    # - sampler: The sampler to add to the chain
    def add(sampler : Sampler::Base)
      with_chain do |chain|
        handle = sampler.acquire_for_chain!
        begin
          @samplers << sampler
        rescue ex
          sampler.release_from_chain(handle)
          raise ex
        end
        LibLlama.llama_sampler_chain_add(chain, handle)
        @samplers.dup
      end
    end

    # Removes a sampler from the chain at the given index.
    # Returns the original Sampler::Base instance with ownership restored.
    def remove(index : Int)
      with_chain do |chain|
        unless 0 <= index < @samplers.size
          raise Error.new("Failed to remove sampler at index #{index}")
        end

        removed_ptr = LibLlama.llama_sampler_chain_remove(chain, index)
        raise Error.new("Failed to remove sampler at index #{index}") if removed_ptr.null?
        sampler = @samplers.delete_at(index)
        sampler.release_from_chain(removed_ptr)
        sampler
      end
    end

    # Samples and accepts a token using the sampler chain
    #
    # Parameters:
    # - ctx: The context to sample from
    # - idx: The index of the logits to sample from (-1 for the last token)
    #
    # Returns:
    # - The sampled token
    #
    # llama.cpp's `llama_sampler_sample` applies the chain, selects a token, and
    # accepts it. Do not call `accept` again for the returned token.
    def sample(ctx : Context, idx : Int32 = -1) : Int32
      with_chain do |chain|
        raise Sampler::Error.new("Cannot sample with an empty sampler chain") if @samplers.empty?

        with_vocabulary_models do |models|
          if models.any? { |model| !model.same?(ctx.generator_model) }
            raise Sampler::Error.new("A sampler uses a vocabulary from a different model")
          end

          ctx.with_native_handle do |handle|
            unless sample_input?(handle, idx)
              raise Sampler::Error.new("No logits or sampled token for output index #{idx}")
            end
            LibLlama.llama_sampler_sample(chain, handle, idx)
          end
        end
      end
    end

    # Accepts a token, updating the internal state of the samplers.
    #
    # This is intended for manual sampling paths that use sampler `apply`; a
    # token returned by `sample` has already been accepted.
    #
    # Parameters:
    # - token: The token to accept
    def accept(token : Int32)
      with_chain do |chain|
        with_vocabulary_models do |models|
          if models.any? { |model| token < 0 || token >= model.vocab.n_tokens }
            raise ArgumentError.new("Token ID is outside the sampler vocabulary")
          end
          LibLlama.llama_sampler_accept(chain, token)
        end
      end
    end

    # Resets the internal state of the sampler chain.
    # Useful when reusing the same chain for multiple independent generations.
    def reset
      with_chain { |chain| with_vocabulary_models { LibLlama.llama_sampler_reset(chain) } }
    end

    # Releases the underlying C resources, including owned samplers
    #
    # Calling this method multiple times is safe; only the first call
    # releases the resources. The finalizer also calls this method, so
    # manual calls are only needed to release resources deterministically,
    # for example before process exit.
    def free : Nil
      close
    end

    # Releases the chain and every sampler whose ownership it accepted.
    def close : Nil
      handle = @mutex.synchronize do
        return if closed?
        raise BusyError.new(self.class.to_s) if @running
        released = @handle
        @handle = Pointer(LibLlama::LlamaSampler).null
        released
      end

      begin
        LibLlama.llama_sampler_free(handle)
      ensure
        @samplers.each do |sampler|
          sampler.release_from_chain(Pointer(LibLlama::LlamaSampler).null)
        end
        @samplers.clear
      end
    end

    def finalize
      close
    rescue
      # Finalizers are a best-effort fallback and must never raise.
    end

    # Print performance information for this sampler chain
    def print_perf
      with_chain { |chain| LibLlama.llama_perf_sampler_print(chain) }
    end

    # Reset performance counters for this sampler chain
    def reset_perf
      with_chain { |chain| LibLlama.llama_perf_sampler_reset(chain) }
    end

    # For C API compatibility
    def to_unsafe
      @handle
    end

    # Returns whether the sampler chain has been released.
    def closed? : Bool
      @handle.null?
    end

    # Returns a checked native handle for internal wrapper use.
    # :nodoc:
    def unsafe_handle! : LibLlama::LlamaSampler*
      ensure_open!
      @handle
    end

    private def with_chain(& : LibLlama::LlamaSampler* -> T) : T forall T
      handle = @mutex.synchronize do
        ensure_open!
        raise BusyError.new(self.class.to_s) if @running
        @running = true
        @handle
      end
      begin
        yield handle
      ensure
        @mutex.synchronize { @running = false }
      end
    end

    private def with_vocabulary_models(& : Array(Model) -> T) : T forall T
      models = @samplers.compact_map(&.vocabulary_model).uniq!
      acquired = 0
      begin
        models.each do |model|
          model.begin_operation!
          acquired += 1
        end
        yield models
      ensure
        acquired.times { |i| models[i].end_operation! }
      end
    end

    private def sample_input?(handle : LibLlama::LlamaContext*, idx : Int32) : Bool
      LibLlama.llama_get_sampled_token_ith(handle, idx) != TOKEN_NULL ||
        !LibLlama.llama_get_sampled_logits_ith(handle, idx).null? ||
        !LibLlama.llama_get_logits_ith(handle, idx).null?
    end

    @handle : LibLlama::LlamaSampler*
    @samplers = [] of Sampler::Base
    @mutex = Mutex.new
    @running = false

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
