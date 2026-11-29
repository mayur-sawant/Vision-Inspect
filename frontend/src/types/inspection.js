/**
 * JSDoc type definitions mirroring backend/app/schemas/inspection.py.
 * Editors (VS Code) use these for autocompletion and type checking in JS.
 */

/**
 * @typedef {{ x: number, y: number, width: number, height: number }} BoundingBox
 *
 * @typedef {Object} AnomalyRegion
 * @property {number} id
 * @property {BoundingBox} bbox               Original-image pixels
 * @property {BoundingBox} bbox_normalized    Fractions (0-1) of width/height
 * @property {number} area_px
 * @property {number} area_pct
 * @property {number} mean_score
 * @property {number} max_score
 *
 * @typedef {'none'|'low'|'medium'|'high'} ExtentLevel
 *
 * @typedef {Object} InspectionResult
 * @property {string} inspection_id
 * @property {string} created_at              ISO 8601
 * @property {string} category
 * @property {'normal'|'anomalous'} prediction
 * @property {boolean} is_anomalous
 * @property {number} anomaly_score           Raw EfficientAD score (not a probability)
 * @property {number} score_ratio             anomaly_score / threshold
 * @property {{ threshold: number, pixel_threshold: number, method: string, rule: string }} decision
 * @property {{ level: ExtentLevel, affected_area_pct: number, region_count: number, rationale: string, note: string }} anomaly_extent
 * @property {AnomalyRegion[]} regions
 * @property {{ total_ms: number, decode_ms: number, preprocess_ms: number, inference_ms: number, postprocess_ms: number }} processing_time
 * @property {{ width: number, height: number, format: string, exif_transposed: boolean }} image
 * @property {{ name: string, version: string, category: string, runtime: string, input_size: number[], calibration_method: string }} model
 * @property {string} explanation
 * @property {{ original: string, heatmap: string, overlay: string, report: string }} links
 * @property {{ original: string, heatmap: string, overlay: string } | null} [visualizations]  data: URLs
 *
 * @typedef {Object} Category
 * @property {string} id
 * @property {string} name
 * @property {boolean} ready
 * @property {string|null} model_version
 * @property {string} status
 */

export {};
