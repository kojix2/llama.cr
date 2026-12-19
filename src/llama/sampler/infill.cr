module Llama
  module Sampler
    # Infill sampler
    #
    # The Infill sampler is designed for fill-in-the-middle (FIM) tasks.
    # It helps to generate text that fits naturally between existing content.
    #
    # Example:
    # ```
    # sampler = Llama::Sampler::Infill.new(model.vocab)
    # ```
    class Infill < Base
      # Creates a new Infill sampler
      #
      # Parameters:
      # - vocab: The vocabulary to use
      #
      # Raises:
      # - Llama::Error if the sampler cannot be created
      def initialize(vocab : Vocab)
        handle = vocab.with_native_handle { |native_vocab| LibLlama.llama_sampler_init_infill(native_vocab) }
        raise Error.new("Failed to create Infill sampler") if handle.null?
        super(handle, vocab)
      end
    end
  end
end
