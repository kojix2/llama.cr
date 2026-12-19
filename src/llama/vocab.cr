require "./error"

module Llama
  # Wrapper for the llama_vocab structure
  class Vocab
    private MAX_NATIVE_BUFFER_ELEMENTS = 64 * 1024 * 1024

    # Creates a new Vocab instance from a raw pointer
    #
    # Note: This constructor is intended for internal use.
    # Users should obtain Vocab instances through Model#vocab.
    def initialize(@handle : LibLlama::LlamaVocab*, @model : Model)
    end

    # Returns the number of tokens in the vocabulary
    def n_tokens : Int32
      LibLlama.llama_vocab_n_tokens(handle!)
    end

    # Returns the raw vocabulary text entry for a token.
    #
    # This is a direct wrapper for `llama_vocab_get_text`. It is useful for
    # inspecting vocabulary entries, but it is not detokenization. Use
    # `detokenize` for token sequences and `token_to_piece` for rendering one
    # token as output text.
    def token_text(token : Int32) : String
      ptr = LibLlama.llama_vocab_get_text(handle!, token)
      String.new(ptr)
    end

    # Returns the raw vocabulary text entry for a token.
    #
    # Prefer `token_text` for vocabulary inspection. Prefer `detokenize` or
    # `token_to_piece` when reconstructing model output.
    @[Deprecated("Use token_text for vocabulary inspection, token_to_piece for a single rendered token, or detokenize for token sequences.")]
    def token_to_text(token : Int32) : String
      token_text(token)
    end

    # Converts a token to a piece of text
    #
    # Parameters:
    # - token: The token to convert
    # - lstrip: Whether to strip leading spaces (0 = no, 1 = yes)
    # - special: Whether to render special tokens
    #
    # Returns:
    # - The rendered token piece
    def token_to_piece(token : Int32, lstrip : Int32 = 0, special : Bool = false) : String
      String.new(token_to_piece_bytes(token, lstrip, special))
    end

    # Converts a token to its raw byte piece. Token pieces are not guaranteed to
    # be standalone UTF-8 and should be passed through StreamingDecoder.
    def token_to_piece_bytes(token : Int32, lstrip : Int32 = 0, special : Bool = false) : Bytes
      buf_size = 128
      buf = Pointer(LibC::Char).malloc(buf_size)

      n = LibLlama.llama_token_to_piece(handle!, token, buf, buf_size, lstrip, special)
      if n < 0
        raise Error.new("Token piece is too large") if n == Int32::MIN || -n > MAX_NATIVE_BUFFER_ELEMENTS
        buf_size = -n
        buf = Pointer(LibC::Char).malloc(buf_size)
        n = LibLlama.llama_token_to_piece(handle!, token, buf, buf_size, lstrip, special)
      end

      if n < 0
        raise Error.new("Failed to convert token to piece")
      end
      if n > buf_size
        raise Error.new("Token piece exceeded the allocated buffer")
      end

      Bytes.new(n) { |i| buf[i].to_u8 }
    end

    # Converts a token sequence into text.
    #
    # This is the inverse of `tokenize` and should be preferred over joining
    # token text entries when reconstructing generated output.
    # Raises `Llama::Error` if the result exceeds the supported buffer size.
    def detokenize(tokens : Array(Int32), remove_special : Bool = true, unparse_special : Bool = false) : String
      return "" if tokens.empty?

      text_len64 = tokens.size.to_i64 * 16 + 16
      if text_len64 > MAX_NATIVE_BUFFER_ELEMENTS
        raise ArgumentError.new("Token sequence is too large to detokenize safely")
      end
      text_len = text_len64.to_i
      text = Pointer(LibC::Char).malloc(text_len)

      n = LibLlama.llama_detokenize(
        handle!,
        tokens.to_unsafe,
        tokens.size,
        text,
        text_len,
        remove_special,
        unparse_special
      )

      if n < 0
        raise Error.new("Detokenized text is too large") if n == Int32::MIN || -n > MAX_NATIVE_BUFFER_ELEMENTS
        text_len = -n
        text = Pointer(LibC::Char).malloc(text_len)
        n = LibLlama.llama_detokenize(
          handle!,
          tokens.to_unsafe,
          tokens.size,
          text,
          text_len,
          remove_special,
          unparse_special
        )
        raise Error.new("Detokenized text is too large") if n == Int32::MIN
      end

      if n < 0
        raise Error.new("Failed to detokenize tokens")
      end
      if n > text_len
        raise Error.new("Detokenized text exceeded the allocated buffer")
      end

      String.new(text, n)
    end

    # Format a token for display
    #
    # Parameters:
    # - token: The token to format
    # - show_id: Whether to show the token ID
    # - show_text: Whether to show the token text
    #
    # Returns:
    # - A formatted string representation of the token
    def format_token(token : Int32, show_id : Bool = true, show_text : Bool = true) : String
      if show_id && show_text
        piece = token_to_piece(token, 0, true)
        "%6d -> '#{piece}'" % token
      elsif show_id
        token.to_s
      elsif show_text
        token_to_piece(token, 0, true)
      else
        ""
      end
    end

    # Tokenizes a string into an array of token IDs
    def tokenize(text : String, add_special : Bool = true, parse_special : Bool = true) : Array(Int32)
      max_tokens64 = text.size.to_i64 * 2
      if max_tokens64 > MAX_NATIVE_BUFFER_ELEMENTS
        raise TokenizationError.new("Input is too large to tokenize safely")
      end
      max_tokens = Math.max(max_tokens64.to_i, 1)
      tokens = Pointer(LibLlama::LlamaToken).malloc(max_tokens)

      n_tokens = LibLlama.llama_tokenize(
        handle!,
        text,
        text.bytesize,
        tokens,
        max_tokens,
        add_special,
        parse_special
      )

      # Check for overflow (new in latest llama.cpp)
      if n_tokens == Int32::MIN
        error_msg = Llama.format_error(
          "Tokenization overflow",
          -6, # Tokenization error
          "text length: #{text.size}, result exceeds Int32 limit"
        )
        raise TokenizationError.new(error_msg)
      end

      if n_tokens < 0
        # If n_tokens is negative, it indicates the required buffer size
        if -n_tokens > MAX_NATIVE_BUFFER_ELEMENTS
          raise TokenizationError.new("Tokenized output is too large")
        end
        max_tokens = -n_tokens
        tokens = Pointer(LibLlama::LlamaToken).malloc(max_tokens)

        n_tokens = LibLlama.llama_tokenize(
          handle!,
          text,
          text.bytesize,
          tokens,
          max_tokens,
          add_special,
          parse_special
        )
      end

      raise Error.new("Failed to tokenize text") if n_tokens < 0
      if n_tokens > max_tokens
        raise TokenizationError.new("Tokenized output exceeded the allocated buffer")
      end

      result = Array(Int32).new(n_tokens)
      n_tokens.times do |i|
        result << tokens[i]
      end

      result
    end

    # Returns whether the model adds BOS token by default
    def add_bos? : Bool
      LibLlama.llama_vocab_get_add_bos(handle!)
    end

    # Returns whether the model adds EOS token by default
    def add_eos? : Bool
      LibLlama.llama_vocab_get_add_eos(handle!)
    end

    # Returns whether the model adds SEP token by default
    def add_sep? : Bool
      LibLlama.llama_vocab_get_add_sep(handle!)
    end

    # Returns the model-specific tokens suppressed during sampling.
    def suppress_tokens : Array(Int32)
      count = 0
      tokens = LibLlama.llama_vocab_get_suppress_tokens(handle!, pointerof(count))
      return [] of Int32 if tokens.null? || count <= 0

      Array(Int32).new(count) { |i| tokens[i] }
    end

    # Special token methods

    # Returns the beginning-of-sentence token ID
    def bos : Int32
      LibLlama.llama_vocab_bos(handle!)
    end

    # Returns the end-of-sentence token ID
    def eos : Int32
      LibLlama.llama_vocab_eos(handle!)
    end

    # Returns the end-of-turn token ID
    def eot : Int32
      LibLlama.llama_vocab_eot(handle!)
    end

    # Returns the newline token ID
    def nl : Int32
      LibLlama.llama_vocab_nl(handle!)
    end

    # Returns the padding token ID
    def pad : Int32
      LibLlama.llama_vocab_pad(handle!)
    end

    # Returns the mask token ID (if defined by the tokenizer)
    def mask : Int32
      LibLlama.llama_vocab_mask(handle!)
    end

    # Checks if a token is an end-of-generation token
    def eog?(token : Int32) : Bool
      LibLlama.llama_vocab_is_eog(handle!, token)
    end

    # Checks if a token is a control token
    def control?(token : Int32) : Bool
      LibLlama.llama_vocab_is_control(handle!, token)
    end

    # Returns the raw pointer to the underlying llama_vocab structure
    def to_unsafe
      @handle
    end

    # Returns the borrowed handle after verifying that its model is alive.
    # :nodoc:
    def unsafe_handle! : LibLlama::LlamaVocab*
      @model.unsafe_handle!
      @handle
    end

    private def handle! : LibLlama::LlamaVocab*
      unsafe_handle!
    end

    @handle : LibLlama::LlamaVocab*
    @model : Model
  end
end
