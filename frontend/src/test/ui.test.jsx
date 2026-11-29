import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { describe, expect, it, vi } from 'vitest';
import ResultView from '../components/ResultView';
import { SystemProvider } from '../hooks/useApi';
import NewInspection from '../pages/NewInspection';
import { anomalousResult, jsonResponse, normalResult } from './fixtures';

const renderResult = (result) =>
  render(
    <MemoryRouter>
      <ResultView result={result} images={result.visualizations} onDownload={() => {}} />
    </MemoryRouter>,
  );

describe('ResultView', () => {
  it('renders an anomalous result with score, extent and regions', () => {
    renderResult(anomalousResult);
    expect(screen.getByText('Visual anomaly detected')).toBeInTheDocument();
    expect(screen.getByText('0.8123')).toBeInTheDocument();
    expect(screen.getByText('Medium')).toBeInTheDocument();
    expect(screen.getAllByText('R1').length).toBeGreaterThan(0);
    expect(screen.getByText(/120, 80 · 40×30/)).toBeInTheDocument();
    expect(screen.getByText(/flagged as anomalous/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Download PDF report/ })).toBeEnabled();
  });

  it('renders a normal result without regions and switches views', () => {
    renderResult(normalResult);
    expect(screen.getByText('No anomaly detected')).toBeInTheDocument();
    expect(screen.getByText(/No region exceeds/)).toBeInTheDocument();
    // Normal results open in compare mode with the before/after slider.
    expect(screen.getByTestId('compare')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('tab', { name: 'Heatmap' }));
    expect(screen.getByAltText('heatmap')).toBeInTheDocument();
  });
});

describe('NewInspection', () => {
  const mockBackend = (categories) =>
    vi.spyOn(globalThis, 'fetch').mockImplementation((url) => {
      if (String(url).endsWith('/health')) {
        return jsonResponse({ status: 'ok', model_ready: categories.some((c) => c.ready), ready_categories: [], artifact_source: 'local', version: '1.0.0', environment: 'test', cached_inspections: 0 });
      }
      return jsonResponse({ categories });
    });

  const renderPage = () =>
    render(
      <MemoryRouter>
        <SystemProvider pollMs={60_000}>
          <NewInspection />
        </SystemProvider>
      </MemoryRouter>,
    );

  it('rejects unsupported files before upload', async () => {
    mockBackend([{ id: 'capsules', name: 'Capsules', ready: true, model_version: 'v1', status: 'operational' }]);
    renderPage();
    const input = screen.getByTestId('file-input');
    fireEvent.change(input, { target: { files: [new File(['hello'], 'notes.txt', { type: 'text/plain' })] } });
    expect(await screen.findByRole('alert')).toHaveTextContent(/Unsupported file type/);
    expect(screen.getByRole('button', { name: /Analyze image/ })).toBeDisabled();
  });

  it('only offers trained categories as operational', async () => {
    mockBackend([
      { id: 'capsules', name: 'Capsules', ready: true, model_version: 'v1', status: 'operational' },
      { id: 'pcb1', name: 'Pcb1', ready: false, model_version: null, status: 'unavailable' },
    ]);
    renderPage();
    const select = screen.getByLabelText('Product category');
    await waitFor(() => expect(select).toHaveValue('capsules'));
    expect(screen.getByRole('option', { name: /Pcb1 — not available/ })).toBeDisabled();
  });

  it('enables analysis once a valid image is selected', async () => {
    mockBackend([{ id: 'capsules', name: 'Capsules', ready: true, model_version: 'v1', status: 'operational' }]);
    renderPage();
    await waitFor(() => expect(screen.getByLabelText('Product category')).toHaveValue('capsules'));
    fireEvent.change(screen.getByTestId('file-input'), {
      target: { files: [new File(['img'], 'capsule.png', { type: 'image/png' })] },
    });
    expect(await screen.findByAltText('Selected product')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Analyze image/ })).toBeEnabled();
  });
});
