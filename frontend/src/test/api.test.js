import { describe, expect, it, vi } from 'vitest';
import { api, API_BASE_URL, ApiError } from '../services/api';
import { anomalousResult, jsonResponse } from './fixtures';

describe('api service', () => {
  it('uploads the image as multipart FormData with the category', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(() => jsonResponse(anomalousResult, 201));
    const img = new File(['bytes'], 'capsule.png', { type: 'image/png' });

    const result = await api.inspect(img, 'capsules');

    expect(result.inspection_id).toBe(anomalousResult.inspection_id);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe(`${API_BASE_URL}/api/v1/inspections`);
    expect(init.method).toBe('POST');
    expect(init.body).toBeInstanceOf(FormData);
    expect(init.body.get('category')).toBe('capsules');
    expect(init.body.get('image').name).toBe('capsule.png');
  });

  it('maps structured backend errors to ApiError', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(() =>
      jsonResponse({ error: 'model_not_ready', message: 'No trained model is loaded.', details: {} }, 503),
    );
    const err = await api.health().catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.status).toBe(503);
    expect(err.code).toBe('model_not_ready');
    expect(err.message).toBe('No trained model is loaded.');
  });

  it('reports network failures clearly', async () => {
    vi.spyOn(globalThis, 'fetch').mockRejectedValue(new TypeError('Failed to fetch'));
    const err = await api.categories().catch((e) => e);
    expect(err.code).toBe('network_error');
    expect(err.message).toMatch(/Cannot reach/);
  });

  it('builds visualization URLs from the configured base URL', () => {
    expect(api.visualizationUrl('abc', 'heatmap')).toBe(`${API_BASE_URL}/api/v1/inspections/abc/visualization?kind=heatmap`);
  });
});
