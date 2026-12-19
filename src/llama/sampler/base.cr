module Llama
  module Sampler
    # Base class for all sampling methods.
    # Sampling is the process of selecting the next token during text generation.
    # This is an abstract class.
    abstract class Base
      include NativeResource

      # Creates a new Sampler instance from a raw pointer.
      #
      # Note: This constructor is intended for internal use.
      def initialize(@handle : LibLlama::LlamaSampler*, @vocab : Vocab? = nil)
        @owned_by_chain = false
      end

      # Returns the raw pointer to the underlying llama_sampler structure.
      def to_unsafe
        @handle
      end

      # Returns whether the sampler's native handle has been released.
      def closed? : Bool
        @handle.null?
      end

      # Returns a checked native handle for internal wrapper use.
      # :nodoc:
      def unsafe_handle! : LibLlama::LlamaSampler*
        ensure_open!
        @vocab.try(&.unsafe_handle!)
        @handle
      end

      # :nodoc:
      protected def acquire_for_chain! : LibLlama::LlamaSampler*
        @ownership_mutex.synchronize do
          handle = unsafe_handle!
          raise Error.new("Sampler is already owned by a sampler chain") if @owned_by_chain
          @owned_by_chain = true
          handle
        end
      end

      # :nodoc:
      protected def release_from_chain(handle : LibLlama::LlamaSampler*) : Nil
        @ownership_mutex.synchronize do
          @handle = handle
          @owned_by_chain = false
          @vocab = nil if handle.null?
        end
      end

      # :nodoc:
      protected def vocabulary_model : Model?
        @vocab.try(&.model)
      end

      # Releases the underlying C resources.
      #
      # Calling this method multiple times is safe. A sampler owned by a
      # SamplerChain is released with the chain instead.
      def free : Nil
        close
      end

      # Releases this sampler when it is not owned by a chain.
      def close : Nil
        handle = @ownership_mutex.synchronize do
          return if @owned_by_chain || @handle.null?
          released = @handle
          @handle = Pointer(LibLlama::LlamaSampler).null
          released
        end
        LibLlama.llama_sampler_free(handle)
        @vocab = nil
      end

      # :nodoc:
      def finalize
        close
      rescue
        # Finalizers are a best-effort fallback and must never raise.
      end

      @handle : LibLlama::LlamaSampler*
      @owned_by_chain : Bool
      @ownership_mutex = Mutex.new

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
end
