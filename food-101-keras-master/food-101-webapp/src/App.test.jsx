import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { vi } from 'vitest';
import App from './App';
import { food101topK, preprocessCanvasImageData } from './utils';

describe('utils', () => {
  it('formats multi-underscore class names and returns top-K sorted', () => {
    const probs = new Float32Array(101);
    probs[41] = 0.75; // french_onion_soup
    probs[95] = 0.20; // sushi
    probs[0] = 0.05;  // apple_pie

    const top = food101topK(probs, 3);
    expect(top).toHaveLength(3);
    expect(top[0]).toEqual({ id: 41, name: 'french onion soup', probability: probs[41] });
    expect(top[1].name).toBe('sushi');
    expect(top[2].name).toBe('apple pie');
  });

  it('normalizes RGBA ImageData to [-1, 1] RGB Float32Array', () => {
    const data = new Uint8ClampedArray([
      0, 128, 255, 255,
      255, 0, 128, 128,
    ]);
    const out = preprocessCanvasImageData({ data, width: 2, height: 1 });
    expect(out).toBeInstanceOf(Float32Array);
    expect(out.length).toBe(6);
    expect(out[0]).toBeCloseTo(-1, 4);
    expect(out[2]).toBeCloseTo(1, 4);
    expect(out[3]).toBeCloseTo(1, 4);
    expect(out[4]).toBeCloseTo(-1, 4);
  });
});

describe('App', () => {
  beforeEach(() => {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(() => ({
      clearRect: vi.fn(),
      drawImage: vi.fn(),
      getImageData: () => ({
        data: new Uint8ClampedArray(299 * 299 * 4),
        width: 299,
        height: 299,
      }),
    }));
  });

  afterEach(() => {
    delete window.KerasJS;
    vi.restoreAllMocks();
  });

  it('renders load button and loads local model files on click', async () => {
    let capturedConfig = null;
    window.KerasJS = {
      Model: class MockModel {
        constructor(cfg) {
          capturedConfig = cfg;
          this.modelDAG = { input_1: {}, dense_1: {} };
          this.layersWithResults = [];
        }
        getLoadingProgress() {
          return 100;
        }
        ready() {
          return Promise.resolve();
        }
        predict() {
          return Promise.resolve({ dense_1: new Float32Array(101) });
        }
      },
    };

    render(<App />);
    expect(screen.getByText('Model Not Loaded')).toBeInTheDocument();

    const btn = screen.getByRole('button', { name: /Load Model/i });
    fireEvent.click(btn);

    expect(capturedConfig).not.toBeNull();
    expect(capturedConfig.filepaths).toEqual({
      model: '/model.json',
      weights: '/model4b.10-0.68_weights.buf',
      metadata: '/model4b.10-0.68_metadata.json',
    });

    await waitFor(() => {
      expect(screen.getByText('Model Ready')).toBeInTheDocument();
      expect(screen.getByRole('button', { name: /Sample: Apple Pie/i })).toBeInTheDocument();
    });
  });

  it('recovers cleanly if model loading fails', async () => {
    window.KerasJS = {
      Model: class FailingModel {
        getLoadingProgress() {
          return 10;
        }
        ready() {
          return Promise.reject(new Error('Network offline'));
        }
      },
    };

    render(<App />);
    fireEvent.click(screen.getByRole('button', { name: /Load Model/i }));

    await waitFor(() => {
      expect(screen.getByText(/Network offline/i)).toBeInTheDocument();
      expect(screen.getByRole('button', { name: /Load Model/i })).toBeInTheDocument();
    });
  });

  it('updates displayed predictions when Top-K selector changes', async () => {
    const probs = new Float32Array(101);
    probs[0] = 0.6;
    probs[57] = 0.2;
    probs[95] = 0.1;
    probs[76] = 0.05;
    probs[53] = 0.03;

    const OriginalImage = window.Image;
    window.Image = class MockImage {
      constructor() {
        this.naturalWidth = 299;
        this.naturalHeight = 299;
      }
      set src(val) {
        this._src = val;
        if (this.onload) {
          setTimeout(() => this.onload(), 0);
        }
      }
    };

    window.KerasJS = {
      Model: class PredictModel {
        constructor() {
          this.modelDAG = { input_1: {}, dense_1: {} };
          this.layersWithResults = [{}, {}];
        }
        getLoadingProgress() {
          return 100;
        }
        ready() {
          return Promise.resolve();
        }
        predict() {
          return Promise.resolve({ dense_1: probs });
        }
      },
    };

    try {
      render(<App />);
      fireEvent.click(screen.getByRole('button', { name: /Load Model/i }));

      await waitFor(() => {
        expect(screen.getByText('Top Prediction')).toBeInTheDocument();
      });

      // Default Top 5 -> 5 rows + 1 header row = 6 table rows
      expect(screen.getAllByRole('row')).toHaveLength(6);

      fireEvent.change(screen.getByRole('combobox'), { target: { value: '3' } });
      expect(screen.getAllByRole('row')).toHaveLength(4);

      fireEvent.change(screen.getByRole('combobox'), { target: { value: '10' } });
      expect(screen.getAllByRole('row')).toHaveLength(11);
    } finally {
      window.Image = OriginalImage;
    }
  });
});
