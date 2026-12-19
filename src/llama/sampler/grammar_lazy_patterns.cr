module Llama
  module Sampler
    # Grammar Lazy Patterns sampler
    #
    # The Grammar Lazy Patterns sampler is an extension of the Grammar sampler
    # that only applies grammar constraints when triggered by specific patterns
    # or tokens. This is useful for mixed-format generation where grammar
    # constraints should only apply to certain parts of the output.
    #
    # Example:
    # ```
    # # Define a JSON grammar that only activates when the text contains "JSON:"
    # grammar = %q{
    #   root ::= object
    #   object ::= "{" ws (string ":" ws value ("," ws string ":" ws value)*)? "}" ws
    #   array ::= "[" ws (value ("," ws value)*)? "]" ws
    #   value ::= object | array | string | number | "true" | "false" | "null"
    #   string ::= "\"" ([^"\\] | "\\" .)* "\""
    #   number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
    #   ws ::= [ \t\n]*
    # }
    #
    # trigger_patterns = ["JSON:"]
    # sampler = Llama::Sampler::GrammarLazyPatterns.new(
    #   model.vocab, grammar, "root", trigger_patterns
    # )
    # ```
    class GrammarLazyPatterns < Base
      # Creates a new Grammar Lazy Patterns sampler
      #
      # Parameters:
      # - vocab: The vocabulary to use
      # - grammar_str: The grammar definition string in GBNF format
      # - grammar_root: The root symbol of the grammar
      # - trigger_patterns: Array of string patterns that will trigger the grammar
      # - trigger_tokens: Array of token IDs that will trigger the grammar
      #
      # Raises:
      # - Llama::Error if the sampler cannot be created
      def initialize(
        vocab : Vocab,
        grammar_str : String,
        grammar_root : String,
        trigger_patterns : Array(String) = [] of String,
        trigger_tokens : Array(Int32) = [] of Int32,
      )
        # Keep the arrays available until the native initializer has copied them.
        patterns = trigger_patterns.dup
        tokens = trigger_tokens.dup
        pattern_ptrs = patterns.map(&.to_unsafe)
        handle = vocab.with_native_handle do |native_vocab|
          LibLlama.llama_sampler_init_grammar_lazy_patterns(
            native_vocab,
            grammar_str,
            grammar_root,
            pattern_ptrs.to_unsafe,
            pattern_ptrs.size,
            tokens.to_unsafe,
            tokens.size
          )
        end
        raise Error.new("Failed to create Grammar Lazy Patterns sampler") if handle.null?
        super(handle, vocab)
      end
    end
  end
end
