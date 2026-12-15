import React, { Component } from 'react';
import './App.css';
import {
  drawImageCoverToCanvas,
  food101topK,
  preprocessCanvasImageData,
} from './utils';

const SAMPLE_IMAGES = [
  { label: 'Sample: Apple Pie', url: '/samples/apple_pie.jpg' },
  { label: 'Sample: Hummus', url: '/samples/hummus.png' },
];

const mapProb = (prob) => `${Math.max(2, prob * 100)}%`;

const ProgressBar = ({ label, percent }) => (
  <div className="progressWrap">
    <div className="progressHeader">
      <span>{label}</span>
      <span>{percent}%</span>
    </div>
    <div className="progressTrack">
      <div
        className="progressFill"
        style={{ width: `${Math.min(100, Math.max(0, Number(percent) || 0))}%` }}
      />
    </div>
  </div>
);

const Predictions = ({ topK }) => {
  const best = topK[0];
  return (
    <div>
      {best && (
        <div className="topWinnerCard">
          <div>
            <div className="winnerLabel">Top Prediction</div>
            <div className="winnerName">{best.name}</div>
          </div>
          <div className="winnerScore">{(best.probability * 100).toFixed(2)}%</div>
        </div>
      )}
      <table className="predictions">
        <thead>
          <tr>
            <th>Dish</th>
            <th>Confidence</th>
          </tr>
        </thead>
        <tbody>
          {topK.map((pred, i) => (
            <tr key={pred.id ?? i}>
              <td className="predLabel">{pred.name}</td>
              <td className="predPercent">
                <div className="predBarRow">
                  <div className="predBarTrack">
                    <div className="predBar" style={{ width: mapProb(pred.probability) }} />
                  </div>
                  <span className="predPercentLabel">{(pred.probability * 100).toFixed(2)}%</span>
                </div>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};

function detectWebGL() {
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl') || canvas.getContext('experimental-webgl');
    return Boolean(
      gl && typeof WebGLRenderingContext !== 'undefined' && gl instanceof WebGLRenderingContext
    );
  } catch {
    return false;
  }
}

class App extends Component {
  constructor(props) {
    super(props);
    const hasWebgl = detectWebGL();

    this.canvasRef = React.createRef();
    this.urlInputRef = React.createRef();
    this.fileInputRef = React.createRef();
    this.loadInterval = null;
    this.classifyInterval = null;
    this.runTimeout = null;
    this.isUnmounted = false;

    this.state = {
      model: null,
      modelLoaded: false,
      modelLoading: false,
      modelLoadingError: null,
      modelRunning: false,
      classifyError: null,
      imageLoading: false,
      imageLoadingError: null,
      isDragging: false,
      loadingPercent: 0,
      classifyPercent: 0,
      rawPreds: null,
      topKCount: 5,
      topK: null,
      inferenceMs: null,
      history: [],
      hasWebgl,
      useGpu: hasWebgl,
      url: SAMPLE_IMAGES[0].url,
    };
  }

  componentDidMount() {
    window.addEventListener('paste', this.handlePaste);
  }

  componentWillUnmount() {
    this.isUnmounted = true;
    window.removeEventListener('paste', this.handlePaste);
    this.clearIntervals();
  }

  clearIntervals = () => {
    if (this.loadInterval) {
      clearInterval(this.loadInterval);
      this.loadInterval = null;
    }
    if (this.classifyInterval) {
      clearInterval(this.classifyInterval);
      this.classifyInterval = null;
    }
    if (this.runTimeout) {
      clearTimeout(this.runTimeout);
      this.runTimeout = null;
    }
  };

  loadModel = () => {
    if (!window.KerasJS || !window.KerasJS.Model) {
      this.setState({
        modelLoading: false,
        modelLoadingError: 'Keras.js runtime failed to load. Ensure /keras.js is served.',
      });
      return;
    }

    this.clearIntervals();
    const model = new window.KerasJS.Model({
      filepaths: {
        model: '/model.json',
        weights: '/model4b.10-0.68_weights.buf',
        metadata: '/model4b.10-0.68_metadata.json',
      },
      gpu: this.state.useGpu,
      layerCallPauses: true,
    });

    this.loadInterval = setInterval(() => {
      if (this.isUnmounted) return;
      const percent = model.getLoadingProgress();
      this.setState({ loadingPercent: percent });
    }, 100);

    this.setState({
      modelLoading: true,
      modelLoadingError: null,
      loadingPercent: 0,
      model,
    });

    model
      .ready()
      .then(() => {
        if (this.isUnmounted) return;
        this.clearIntervals();
        this.setState({
          loadingPercent: 100,
          modelLoading: false,
          modelLoaded: true,
          modelLoadingError: null,
        });
        this.runTimeout = setTimeout(() => {
          if (!this.isUnmounted) {
            this.loadImageToCanvas(this.state.url);
          }
        }, 100);
      })
      .catch((err) => {
        if (this.isUnmounted) return;
        this.clearIntervals();
        this.setState({
          modelLoading: false,
          modelLoaded: false,
          modelLoadingError: err?.message || 'Failed to load model files.',
        });
      });
  };

  loadImageToCanvas = (sourceUrl) => {
    if (!sourceUrl) return;

    this.setState({
      url: sourceUrl,
      imageLoadingError: null,
      classifyError: null,
      imageLoading: true,
      classifyPercent: 0,
      topK: null,
      rawPreds: null,
      inferenceMs: null,
    });

    const img = new Image();
    if (/^https?:\/\//i.test(sourceUrl)) {
      img.crossOrigin = 'anonymous';
    }

    img.onload = () => {
      if (this.isUnmounted) return;
      try {
        const canvas = this.canvasRef.current;
        if (!canvas) {
          throw new Error('Input canvas is not mounted.');
        }
        drawImageCoverToCanvas(img, canvas, 299);
        this.setState({
          imageLoadingError: null,
          imageLoading: false,
          modelRunning: true,
        });
        this.runTimeout = setTimeout(() => {
          if (!this.isUnmounted) {
            this.runModel(sourceUrl);
          }
        }, 50);
      } catch (err) {
        this.setState({
          imageLoadingError: err?.message || 'Could not draw image onto canvas.',
          imageLoading: false,
          modelRunning: false,
        });
      }
    };

    img.onerror = () => {
      if (this.isUnmounted) return;
      this.setState({
        imageLoadingError:
          'Failed to load image. Remote URLs must allow CORS, or upload/drop a local file instead.',
        imageLoading: false,
        modelRunning: false,
      });
    };

    img.src = sourceUrl;
  };

  runModel = (sourceUrl = this.state.url) => {
    const canvas = this.canvasRef.current;
    const activeModel = this.state.model;
    if (!canvas || !activeModel) {
      this.setState({ modelRunning: false });
      return;
    }

    const ctx = canvas.getContext('2d');
    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const processed = preprocessCanvasImageData(imageData);
    const inputData = { input_1: processed };
    const startTime = performance.now();

    const totalLayers = Object.keys(activeModel.modelDAG || {}).length || 1;
    if (this.classifyInterval) {
      clearInterval(this.classifyInterval);
    }
    this.classifyInterval = setInterval(() => {
      if (this.isUnmounted) return;
      const completedLayers = (activeModel.layersWithResults || []).length;
      this.setState({
        classifyPercent: ((completedLayers / totalLayers) * 100).toFixed(1),
      });
    }, 50);

    activeModel
      .predict(inputData)
      .then((outputData) => {
        if (this.isUnmounted) return;
        clearInterval(this.classifyInterval);
        this.classifyInterval = null;
        const preds = outputData && outputData.dense_1;
        if (!preds) {
          throw new Error('Model output did not include dense_1 probabilities.');
        }

        const elapsedMs = Math.round(performance.now() - startTime);
        const topK = food101topK(preds, this.state.topKCount);
        let thumbnail = sourceUrl;
        try {
          thumbnail = canvas.toDataURL('image/jpeg', 0.75);
        } catch {
          // Keep sourceUrl fallback if canvas export isn't supported
        }

        this.setState((prev) => {
          const entry = {
            id: `${Date.now()}-${Math.random()}`,
            thumbnail,
            rawPreds: preds,
            topPred: topK[0],
            inferenceMs: elapsedMs,
          };
          const nextHistory = topK[0] ? [entry, ...prev.history].slice(0, 6) : prev.history;
          return {
            rawPreds: preds,
            topK,
            inferenceMs: elapsedMs,
            classifyPercent: '100.0',
            modelRunning: false,
            classifyError: null,
            history: nextHistory,
          };
        });
      })
      .catch((err) => {
        if (this.isUnmounted) return;
        clearInterval(this.classifyInterval);
        this.classifyInterval = null;
        this.setState({
          modelRunning: false,
          classifyError: err?.message || 'Inference failed while running the model.',
        });
      });
  };

  readImageFile = (file) => {
    if (!file || !file.type.startsWith('image/')) {
      this.setState({ imageLoadingError: 'Please choose a valid image file (JPG, PNG, WebP).' });
      return;
    }
    const reader = new FileReader();
    reader.onload = (e) => {
      const dataUrl = e.target && e.target.result;
      if (dataUrl) {
        this.loadImageToCanvas(dataUrl);
      }
    };
    reader.onerror = () => {
      this.setState({ imageLoadingError: 'Failed to read selected image file.' });
    };
    reader.readAsDataURL(file);
  };

  handleFileChange = (event) => {
    const file = event.target.files && event.target.files[0];
    if (file) {
      this.readImageFile(file);
    }
  };

  handlePaste = (event) => {
    if (!this.state.modelLoaded || this.state.modelRunning || this.state.imageLoading) {
      return;
    }
    const items = event.clipboardData && event.clipboardData.items;
    if (!items) return;
    for (let i = 0; i < items.length; i += 1) {
      if (items[i].type && items[i].type.startsWith('image/')) {
        const file = items[i].getAsFile();
        if (file) {
          this.readImageFile(file);
          break;
        }
      }
    }
  };

  handleDragOver = (event) => {
    event.preventDefault();
    if (this.state.modelLoaded && !this.state.isDragging) {
      this.setState({ isDragging: true });
    }
  };

  handleDragLeave = (event) => {
    event.preventDefault();
    if (this.state.isDragging) {
      this.setState({ isDragging: false });
    }
  };

  handleDrop = (event) => {
    event.preventDefault();
    this.setState({ isDragging: false });
    if (!this.state.modelLoaded || this.state.modelRunning || this.state.imageLoading) {
      return;
    }
    const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
    if (file) {
      this.readImageFile(file);
    }
  };

  classifyNewUrl = (event) => {
    if (event) event.preventDefault();
    const newUrl = this.urlInputRef.current ? this.urlInputRef.current.value.trim() : '';
    if (!newUrl) return;
    this.loadImageToCanvas(newUrl);
  };

  handleTopKChange = (event) => {
    const nextK = Number(event.target.value);
    this.setState((prev) => ({
      topKCount: nextK,
      topK: prev.rawPreds ? food101topK(prev.rawPreds, nextK) : prev.topK,
    }));
  };

  restoreHistoryEntry = (entry) => {
    if (!entry || !entry.rawPreds) return;
    const topK = food101topK(entry.rawPreds, this.state.topKCount);
    this.setState({
      rawPreds: entry.rawPreds,
      topK,
      inferenceMs: entry.inferenceMs,
      imageLoadingError: null,
      classifyError: null,
    });
    const canvas = this.canvasRef.current;
    if (canvas && entry.thumbnail) {
      const img = new Image();
      img.onload = () => {
        if (!this.isUnmounted && this.canvasRef.current) {
          drawImageCoverToCanvas(img, this.canvasRef.current, 299);
        }
      };
      img.src = entry.thumbnail;
    }
  };

  render() {
    const {
      loadingPercent,
      modelLoaded,
      modelLoading,
      modelLoadingError,
      modelRunning,
      classifyError,
      imageLoading,
      imageLoadingError,
      isDragging,
      classifyPercent,
      topKCount,
      topK,
      inferenceMs,
      history,
      hasWebgl,
      useGpu,
      url,
    } = this.state;

    const busy = modelRunning || imageLoading;

    return (
      <div className="App">
        <header className="appHeader">
          <div>
            <h1 className="appTitle">Food-101 Classifier</h1>
            <p className="appSubtitle">
              In-browser InceptionV3 inference powered by Keras.js (101 food dishes)
            </p>
          </div>
          <div className="statusBadges">
            <span className={`badge ${modelLoaded ? 'badgeReady' : ''}`}>
              {modelLoaded ? 'Model Ready' : modelLoading ? 'Loading Model' : 'Model Not Loaded'}
            </span>
            <span className="badge">{useGpu ? 'WebGL GPU' : 'CPU Mode'}</span>
          </div>
        </header>

        {!modelLoaded && (
          <section className="card initCard">
            <p className="intro">
              Click <strong>Load Model</strong> to load the local InceptionV3 Food-101 weights
              (~85 MB) directly in your browser.
            </p>

            {!modelLoading && (
              <div className="loadControls">
                <button type="button" className="primaryBtn" onClick={this.loadModel}>
                  Load Model (85 MB Local)
                </button>
                {hasWebgl && (
                  <label className="gpuToggle">
                    <input
                      type="checkbox"
                      checked={useGpu}
                      onChange={(e) => this.setState({ useGpu: e.target.checked })}
                    />
                    Use WebGL GPU acceleration
                  </label>
                )}
              </div>
            )}

            {modelLoading && <ProgressBar label="Loading weights" percent={loadingPercent} />}
            {modelLoadingError && <div className="errorBanner">{modelLoadingError}</div>}
          </section>
        )}

        {modelLoaded && (
          <section className="card controlsBar">
            <div className="controlsTopRow">
              <div className="sampleButtons">
                {SAMPLE_IMAGES.map((sample) => (
                  <button
                    key={sample.url}
                    type="button"
                    disabled={busy}
                    className={`secondaryBtn ${url === sample.url ? 'activeBtn' : ''}`}
                    onClick={() => this.loadImageToCanvas(sample.url)}
                  >
                    {sample.label}
                  </button>
                ))}
              </div>

              <label className="uploadBtn">
                Upload Image
                <input
                  ref={this.fileInputRef}
                  type="file"
                  accept="image/*"
                  disabled={busy}
                  onChange={this.handleFileChange}
                />
              </label>
            </div>

            <form className="urlForm" onSubmit={this.classifyNewUrl}>
              <input
                type="text"
                ref={this.urlInputRef}
                disabled={busy}
                aria-label="CORS-enabled Image URL"
                placeholder="Paste a CORS-enabled image URL (https://...)"
              />
              <button type="submit" className="secondaryBtn" disabled={busy}>
                Classify URL
              </button>
            </form>

            {imageLoading && <ProgressBar label="Preparing image" percent={100} />}
            {modelRunning && <ProgressBar label="Classifying image" percent={classifyPercent} />}
            {imageLoadingError && <div className="errorBanner">{imageLoadingError}</div>}
            {classifyError && <div className="errorBanner">{classifyError}</div>}
          </section>
        )}

        <div className="mainGrid">
          <section
            className="card canvasPanel"
            onDragOver={this.handleDragOver}
            onDragLeave={this.handleDragLeave}
            onDrop={this.handleDrop}
          >
            <div className={`dropZone ${isDragging ? 'dropZoneActive' : ''}`}>
              <canvas ref={this.canvasRef} id="input-canvas" width="299" height="299" />
            </div>
            <p className="dropHint">
              {modelLoaded
                ? '299×299 model input · Drag & drop an image or press Ctrl+V to paste'
                : 'Load the model above to start classifying food images'}
            </p>
          </section>

          <section className="card">
            <div className="resultsHeader">
              <h2 className="resultsTitle">
                Predictions{inferenceMs !== null ? ` (${(inferenceMs / 1000).toFixed(2)}s)` : ''}
              </h2>
              <label className="topKSelector">
                Show Top
                <select value={topKCount} onChange={this.handleTopKChange}>
                  <option value={3}>3</option>
                  <option value={5}>5</option>
                  <option value={10}>10</option>
                </select>
              </label>
            </div>

            {topK && topK.length > 0 ? (
              <Predictions topK={topK} />
            ) : (
              <div className="emptyState">
                {modelRunning
                  ? 'Running InceptionV3 layers...'
                  : 'Select a sample or upload a food image to see top predictions.'}
              </div>
            )}
          </section>
        </div>

        {history.length > 0 && (
          <section className="historySection">
            <h3 className="historyTitle">Recent Predictions</h3>
            <div className="historyGrid">
              {history.map((entry) => (
                <button
                  key={entry.id}
                  type="button"
                  className="historyItem"
                  onClick={() => this.restoreHistoryEntry(entry)}
                >
                  <img
                    className="historyThumb"
                    src={entry.thumbnail}
                    alt={entry.topPred ? entry.topPred.name : 'Classified food'}
                  />
                  <div>
                    <div className="historyName">{entry.topPred?.name}</div>
                    <div className="historyProb">
                      {((entry.topPred?.probability || 0) * 100).toFixed(1)}%
                    </div>
                  </div>
                </button>
              ))}
            </div>
          </section>
        )}
      </div>
    );
  }
}

export default App;
