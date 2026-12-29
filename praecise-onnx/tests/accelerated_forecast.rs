//! A small, static forecast graph. Run separately because execution-provider
//! options are process-wide. The graph has no trained weights.
use base64::Engine;
use praecise_hardware::Machine;
use praecise_onnx::forecast::{ForecastConfig, ForecastModel, GenericForecast};
use praecise_onnx::session::{self, ExecutionOptions, Gpus, OnnxConfig, OnnxSettings};

// ONNX opset 17. x [1,4] -> MatMul with two stacked 2x2 identities ->
// ReLU -> y [1,2]. Keep the test independent of Python and model downloads.
const FIXTURE: &str = "CAg6ggEKEQoBeAoBdxIBaCIGTWF0TXVsCgwKAWgSAXkiBFJlbHUSCGZvcmVjYXN0KisIBAgCEAFCAXdKIAAAgD8AAAAAAAAAAAAAgD8AAIA/AAAAAAAAAAAAAIA/WhMKAXgSDgoMCAESCAoCCAEKAggEYhMKAXkSDgoMCAESCAoCCAEKAggCQgIQEQ==";

#[test]
#[ignore = "requires an accelerator and an ONNX Runtime with the matching provider"]
fn forecast_without_ort_cpu_fallback() {
    let gpus = Gpus::from(&Machine::detect());
    assert!(session::install(
        OnnxSettings::resolve(&OnnxConfig::default(), 4),
        gpus
    ));
    assert!(session::set_execution_options(ExecutionOptions {
        require_full_provider: true,
        coreml_fast_prediction: true,
    }));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("forecast.onnx");
    std::fs::write(
        &path,
        base64::engine::general_purpose::STANDARD
            .decode(FIXTURE)
            .unwrap(),
    )
    .unwrap();
    let model = GenericForecast::from_onnx(path, 4, 2, None, None).unwrap();
    let cfg = ForecastConfig {
        horizon: 2,
        ..Default::default()
    };
    assert_eq!(
        model.forecast(&[1., 2., 3., 4.], &cfg).unwrap().point,
        [4., 6.]
    );
    assert_eq!(
        model.forecast(&[-1., 2., -3., 4.], &cfg).unwrap().point,
        [0., 6.]
    );
    assert!(!session::set_execution_options(ExecutionOptions::default()));
    eprintln!("forecast providers: {:?}", session::accelerators().unwrap());
}
