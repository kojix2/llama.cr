# The public option getters match their constructor keyword names.
module Llama
  enum Pooling
    None
    Mean
    Cls
    Last
    Rank

    def to_native : LibLlama::LlamaPoolingType
      case self
      in .none? then LibLlama::LlamaPoolingType::NONE
      in .mean? then LibLlama::LlamaPoolingType::MEAN
      in .cls?  then LibLlama::LlamaPoolingType::CLS
      in .last? then LibLlama::LlamaPoolingType::LAST
      in .rank? then LibLlama::LlamaPoolingType::RANK
      end
    end
  end

  class ModelOptions
    getter gpu_layers : Int32
    getter use_mmap : Bool   # ameba:disable Naming/QueryBoolMethods
    getter use_mlock : Bool  # ameba:disable Naming/QueryBoolMethods
    getter vocab_only : Bool # ameba:disable Naming/QueryBoolMethods
    getter lazy_mode : LazyMode
    getter check_tensors : Bool # ameba:disable Naming/QueryBoolMethods

    def initialize(
      @gpu_layers : Int32 = 0,
      @use_mmap : Bool = true,
      @use_mlock : Bool = false,
      @vocab_only : Bool = false,
      @lazy_mode : LazyMode = LazyMode::AUTO,
      @check_tensors : Bool = false,
    )
    end
  end

  class ContextOptions
    getter context_size : UInt32
    getter batch_size : UInt32
    getter micro_batch_size : UInt32
    getter threads : Int32?
    getter batch_threads : Int32?
    getter embeddings : Bool  # ameba:disable Naming/QueryBoolMethods
    getter offload_kqv : Bool # ameba:disable Naming/QueryBoolMethods
    getter op_offload : Bool  # ameba:disable Naming/QueryBoolMethods
    getter moe_cache_size : UInt64

    def initialize(
      @context_size : UInt32 = 0_u32,
      @batch_size : UInt32 = 512_u32,
      @micro_batch_size : UInt32 = 512_u32,
      @threads : Int32? = nil,
      @batch_threads : Int32? = nil,
      @embeddings : Bool = false,
      @offload_kqv : Bool = false,
      @op_offload : Bool = false,
      @moe_cache_size : UInt64 = 0_u64,
    )
      raise ArgumentError.new("batch_size must be positive") if @batch_size == 0
      raise ArgumentError.new("micro_batch_size must be positive") if @micro_batch_size == 0
      raise ArgumentError.new("threads must be positive") if @threads.try { |v| v <= 0 }
      raise ArgumentError.new("batch_threads must be positive") if @batch_threads.try { |v| v <= 0 }
    end
  end

  class GenerationOptions
    getter max_tokens : Int32
    getter sampling : Sampling::Plan
    getter include_stop : Bool # ameba:disable Naming/QueryBoolMethods
    getter cancellation : Cancellation?

    def initialize(
      @max_tokens : Int32 = 256,
      stop : Array(String) = [] of String,
      @sampling : Sampling::Plan = Sampling.default,
      @include_stop : Bool = false,
      @cancellation : Cancellation? = nil,
    )
      raise ArgumentError.new("max_tokens must be positive") if @max_tokens <= 0
      raise ArgumentError.new("stop sequences must not be empty") if stop.any?(&.empty?)
      @stop = stop.dup
    end

    def stop : Array(String)
      @stop.dup
    end

    @stop : Array(String)
  end
end
