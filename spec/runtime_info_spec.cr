require "./spec_helper"

describe Llama::RuntimeInfo do
  it "reports the loaded runtime and backend capabilities" do
    info = Llama.runtime_info
    info.wrapper_version.should eq(Llama::VERSION)
    info.expected_build.should eq("b13368")
    info.reported_version.should eq(Llama.llama_cpp_version)
    {"1.2.0", "1.2.0-dev"}.should contain(info.reported_version)
    Llama.check_compatibility!
    info.backend_count.should be > 0_u64
    info.system_info.should_not be_empty
  end
end
