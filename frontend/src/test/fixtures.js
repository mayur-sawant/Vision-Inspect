// Shape-accurate API fixtures for UI tests (not model output).
const PIXEL = 'data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ==';

export const anomalousResult = {
  inspection_id: 'abc123def4567890abc123def4567890',
  created_at: '2026-11-21T10:00:00Z',
  category: 'capsules',
  prediction: 'anomalous',
  is_anomalous: true,
  anomaly_score: 0.8123,
  score_ratio: 1.62,
  decision: { threshold: 0.5, pixel_threshold: 0.45, method: 'normal_validation_quantile', rule: 'anomalous if anomaly_score > threshold' },
  anomaly_extent: { level: 'medium', affected_area_pct: 1.25, region_count: 1, rationale: 'Score is 1.62x the calibrated threshold.', note: 'heuristic' },
  regions: [
    { id: 1, bbox: { x: 120, y: 80, width: 40, height: 30 }, bbox_normalized: { x: 0.375, y: 0.4, width: 0.125, height: 0.15 }, area_px: 1100, area_pct: 1.25, mean_score: 0.6, max_score: 0.9 },
  ],
  processing_time: { total_ms: 412, decode_ms: 12, preprocess_ms: 4, inference_ms: 350, postprocess_ms: 46 },
  image: { width: 320, height: 200, format: 'PNG', exif_transposed: false },
  model: { name: 'EfficientAD-S', version: 'efficientad-s-capsules-test', category: 'capsules', runtime: 'onnxruntime', input_size: [256, 256], calibration_method: 'normal_validation_quantile' },
  explanation: 'The image deviates from the learned normal appearance and is flagged as anomalous.',
  links: { original: '/o', heatmap: '/h', overlay: '/v', report: '/r' },
  visualizations: { original: PIXEL, heatmap: PIXEL, overlay: PIXEL },
};

export const normalResult = {
  ...anomalousResult,
  inspection_id: 'ffff0000ffff0000ffff0000ffff0000',
  prediction: 'normal',
  is_anomalous: false,
  anomaly_score: 0.21,
  score_ratio: 0.42,
  anomaly_extent: { level: 'none', affected_area_pct: 0, region_count: 0, rationale: 'Below threshold.', note: 'heuristic' },
  regions: [],
  explanation: 'The image is consistent with normal capsules.',
};

export function jsonResponse(body, status = 200) {
  return Promise.resolve(new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } }));
}
