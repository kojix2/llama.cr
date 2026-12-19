require "spec"
require "../src/llama/raw"

describe "require llama/raw" do
  it "exposes the pinned upstream declarations without the wrapper API" do
    Llama::LibLlama::LLAMA_DEFAULT_SEED.should eq(0xffff_ffff_u32)
    Llama::LibLlama::LLAMA_TOKEN_NULL.should eq(-1)
    Llama::LibLlama::LLAMA_SESSION_VERSION.should eq(11)
    Llama::LibLlama::LLAMA_STATE_SEQ_VERSION.should eq(4)
    Llama::LibLlama::LLAMA_DRY_MAX_SEQ_BREAKERS.should eq(64)
    Llama::LibLlama::LlamaVocabType::TEST.value.should eq(7)
    Llama::LibLlama::LlamaVocabType::PLAMO3.value.should eq(8)
    Llama::LibLlama::LlamaFtype::MOSTLY_F8_E4M3.value.should eq(42)
    Llama::LibLlama::LlamaFtype::MOSTLY_PTQ1_0.value.should eq(143)
    Llama::LibLlama::LlamaDflashVariant::NONE.value.should eq(-1)
    Llama::LibLlama::LlamaDflashVariant::DSPARK.value.should eq(2)

    token = 7.as(Llama::LibLlama::LlamaToken)
    token.should eq(7)
  end

  it "reads the native quantization defaults from the expanded struct" do
    params = Llama::LibLlama.llama_model_quantize_default_params

    params.ftype.should eq(Llama::LibLlama::LlamaFtype::MOSTLY_Q8_0)
    params.activations.null?.should be_true
    params.statistics.null?.should be_true
    params.stats_schema.null?.should be_true
    params.target_bpw.should eq(-1.0_f32)
    params.target_size.should eq(-1_i64)
    params.state_file.null?.should be_true
    params.target_exclude.null?.should be_true
    params.abort_callback.pointer.null?.should be_true
    params.abort_callback_data.null?.should be_true
  end
end
