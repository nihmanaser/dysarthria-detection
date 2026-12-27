
import { useState, useRef } from "react";
import axios from "axios";
import {
  Activity,
  AudioWaveform,
  Upload,
  FileAudio,
  Play,
  LoaderCircle,
  CheckCircle2,
  AlertCircle,
  Clock,
  ChartNoAxesCombined,
  HeartPulse,
  RefreshCw,
  Mic,
  Square,
} from "lucide-react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from "recharts";
import "./App.css";

const API_URL = "http://127.0.0.1:8000";



function createWavBlob(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  const writeString = (offset, text) => {
    for (let i = 0; i < text.length; i++) {
      view.setUint8(offset + i, text.charCodeAt(i));
    }
  };

  writeString(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;

  for (let i = 0; i < samples.length; i++) {
    const sample = Math.max(-1, Math.min(1, samples[i]));

    view.setInt16(
      offset,
      sample < 0 ? sample * 32768 : sample * 32767,
      true
    );

    offset += 2;
  }

  return new Blob([buffer], { type: "audio/wav" });
}

function resampleAudio(samples, originalRate, targetRate) {
  if (originalRate === targetRate) return samples;

  const ratio = originalRate / targetRate;
  const newLength = Math.floor(samples.length / ratio);
  const output = new Float32Array(newLength);

  for (let i = 0; i < newLength; i++) {
    const position = i * ratio;
    const index = Math.floor(position);
    const fraction = position - index;

    const nextIndex = Math.min(index + 1, samples.length - 1);

    output[i] =
      samples[index] * (1 - fraction) +
      samples[nextIndex] * fraction;
  }

  return output;
}

function App() {
  const [file, setFile] = useState(null);
  const [transcript, setTranscript] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [history, setHistory] = useState([]);
  const [isRecording, setIsRecording] = useState(false);
  const [recordingError, setRecordingError] = useState("");
  const [audioPreview, setAudioPreview] = useState("");

  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const recordingRef = useRef(null);
  


const startRecording = async () => {
  try {
    setRecordingError("");
    setError("");
    setResult(null);

    const stream = await navigator.mediaDevices.getUserMedia({
      audio: true,
    });

    const audioContext = new AudioContext();

    const source = audioContext.createMediaStreamSource(stream);

    const processor = audioContext.createScriptProcessor(
      4096,
      1,
      1
    );

    const recordedChunks = [];

    processor.onaudioprocess = (event) => {
      const input = event.inputBuffer.getChannelData(0);
      recordedChunks.push(new Float32Array(input));
    };

    source.connect(processor);
    processor.connect(audioContext.destination);

    recordingRef.current = {
      stream,
      audioContext,
      source,
      processor,
      recordedChunks,
    };

    setIsRecording(true);

  } catch (err) {
    console.error("Microphone error:", err);

    setRecordingError(
      err.message || "Unable to access microphone."
    );
  }
};

const stopRecording = async () => {
  const recording = recordingRef.current;

  if (!recording) return;

  setIsRecording(false);

  const {
    stream,
    audioContext,
    source,
    processor,
    recordedChunks,
  } = recording;

  try {
    processor.disconnect();
    source.disconnect();

    stream.getTracks().forEach((track) => track.stop());

    const totalLength = recordedChunks.reduce(
      (total, chunk) => total + chunk.length,
      0
    );

    if (totalLength === 0) {
      throw new Error("No audio was captured. Please try again.");
    }

    const combinedSamples = new Float32Array(totalLength);

    let offset = 0;

    for (const chunk of recordedChunks) {
      combinedSamples.set(chunk, offset);
      offset += chunk.length;
    }

    const originalRate = audioContext.sampleRate;

    await audioContext.close();

    // Standardise microphone audio to 16 kHz.
    const processedSamples = resampleAudio(
      combinedSamples,
      originalRate,
      16000
    );

    const wavBlob = createWavBlob(processedSamples, 16000);

    const wavFile = new File(
      [wavBlob],
      `recording_${Date.now()}.wav`,
      { type: "audio/wav" }
    );

    setFile(wavFile);
    setTranscript("");

    if (audioPreview) {
      URL.revokeObjectURL(audioPreview);
    }

    setAudioPreview(URL.createObjectURL(wavFile));

    const fileInput = document.getElementById("audio-upload");

    if (fileInput) fileInput.value = "";

    console.log("WAV recording created:", wavFile);
    console.log("Sample rate: 16000 Hz");

  } catch (err) {
    console.error("Recording error:", err);
    setRecordingError(`Recording failed: ${err.message}`);

    if (audioContext.state !== "closed") {
      await audioContext.close();
    }

    stream.getTracks().forEach((track) => track.stop());

  } finally {
    recordingRef.current = null;
  }
};

  const handleFileChange = (event) => {
    const selectedFile = event.target.files?.[0];

    setError("");
    setResult(null);

    if (!selectedFile) return;

    if (!selectedFile.name.toLowerCase().endsWith(".wav")) {
      setFile(null);
      setError("Please upload a WAV audio file.");
      return;
    }

    setFile(selectedFile);
  };

  const analyzeSpeech = async () => {
    if (!file) {
      setError("Please select a WAV file first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    const formData = new FormData();
    formData.append("audio_file", file);

    if (transcript.trim()) {
      formData.append("transcript", transcript.trim());
    }

    try {
      const response = await axios.post(
        `${API_URL}/predict`,
        formData
      );

      setResult(response.data);

      setHistory((previous) => [
        {
          id: Date.now(),
          filename: file.name,
          prediction: response.data.prediction,
          score: response.data.dysarthria_score,
          time: new Date().toLocaleTimeString(),
        },
        ...previous,
      ]);
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        "Unable to analyze the audio. Check that the FastAPI server is running."
      );
    } finally {
      setLoading(false);
    }
  };

  const resetAnalysis = () => {
    setFile(null);
    setTranscript("");
    setResult(null);
    setError("");

    const fileInput = document.getElementById("audio-upload");
    if (fileInput) fileInput.value = "";
  };
  
  const mfccData = result
  ? Array.from({ length: 13 }, (_, i) => ({
      name: `MFCC ${i + 1}`,
      mean: result.features[`mfcc_${i + 1}_mean`] ?? 0,
      std: result.features[`mfcc_${i + 1}_std`] ?? 0,
    }))
  : [];
  
  const pitchData = result
  ? [
      { label: "Mean pitch", value: result.features.pitch_mean, unit: "Hz" },
      { label: "Pitch variation", value: result.features.pitch_std, unit: "Hz" },
    ]
  : [];
  
  const voiceQuality = result
  ? [
      { label: "Jitter", value: result.features.jitter },
      { label: "Shimmer", value: result.features.shimmer },
      { label: "HNR", value: result.features.hnr },
    ]
  : [];

  const isDysarthria = result?.prediction === "Dysarthria";

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <AudioWaveform size={25} />
          </div>
          <div>
            <h2>Vocalis</h2>
            <span>Speech Intelligence</span>
          </div>
        </div>

        <div className="sidebar-section">
          <p className="sidebar-heading">WORKSPACE</p>
          <div className="nav-item active">
            <Activity size={19} />
            <span>Speech Analysis</span>
          </div>
          <div className="nav-item">
            <Clock size={19} />
            <span>Analysis History</span>
          </div>
        </div>

        <div className="sidebar-bottom">
          <div className="system-status">
            <span className="status-dot"></span>
            <span>Analysis system</span>
            <strong>Ready</strong>
          </div>
          <p>Experimental research prototype</p>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <p className="breadcrumb">Workspace / Speech Analysis</p>
            <h1>Speech Analysis Dashboard</h1>
          </div>
          <div className="topbar-status">
            <span className="status-dot"></span>
            Backend connected
          </div>
        </header>

        <section className="welcome-section">
          <div>
            <p className="eyebrow">AI-POWERED SPEECH ANALYSIS</p>
            <h2>Understand speech patterns.</h2>
            <p>
              Upload a speech recording to extract acoustic features
              and generate an experimental classification result.
            </p>
          </div>
          <div className="welcome-icon">
            <AudioWaveform size={58} strokeWidth={1.3} />
          </div>
        </section>

        <section className="dashboard-grid">
          <div className="panel upload-panel">
            <div className="panel-heading">
              <div className="heading-icon">
                <Upload size={20} />
              </div>
              <div>
                <h3>Upload speech recording</h3>
                <p>Choose a WAV file for analysis</p>
              </div>
            </div>

            
<div className="microphone-section">
  <div className="microphone-heading">
    <Mic size={19} />
    <div>
      <strong>Record speech</strong>
      <span>Use your microphone to record directly.</span>
    </div>
  </div>

  <div className="recording-actions">
    {!isRecording ? (
      <button
        className="record-button"
        onClick={startRecording}
      >
        <Mic size={17} />
        Start Recording
      </button>
    ) : (
      <button
        className="stop-button"
        onClick={stopRecording}
      >
        <Square size={16} />
        Stop Recording
      </button>
    )}

    {isRecording && (
      <span className="recording-indicator">
        <span className="recording-dot"></span>
        Recording...
      </span>
    )}
  </div>

  {recordingError && (
    <div className="error-message">
      <AlertCircle size={16} />
      {recordingError}
    </div>
  )}

  {audioPreview && file && (
    <div className="audio-preview">
      <p>Recorded audio: {file.name}</p>
      <audio controls src={audioPreview} />
    </div>
  )}
</div>

<div className="upload-divider">
  <span>OR UPLOAD AN AUDIO FILE</span>
</div>


            <label className="upload-area" htmlFor="audio-upload">
              <div className="upload-icon">
                <FileAudio size={30} />
              </div>
              <h4>
                {file ? file.name : "Choose an audio file"}
              </h4>
              <p>
                {file
                  ? `${(file.size / 1024).toFixed(1)} KB`
                  : "Click to browse your files"}
              </p>
              <span className="file-type">WAV FORMAT ONLY</span>
              <input
                id="audio-upload"
                type="file"
                accept=".wav,audio/wav"
                onChange={handleFileChange}
                hidden
              />
            </label>

            <div className="transcript-field">
              <label htmlFor="transcript">Speech transcript (optional)</label>
              <textarea
                id="transcript"
                rows="3"
                placeholder="Enter the words spoken in the recording..."
                value={transcript}
                onChange={(e) => setTranscript(e.target.value)}
              />
              <span>
                Used to calculate the transcript-based word rate.
              </span>
            </div>

            {error && (
              <div className="error-message">
                <AlertCircle size={17} />
                {error}
              </div>
            )}

            <div className="upload-actions">
              <button
                className="primary-button"
                onClick={analyzeSpeech}
                disabled={loading || !file}
              >
                {loading ? (
                  <>
                    <LoaderCircle className="spin" size={18} />
                    Analyzing...
                  </>
                ) : (
                  <>
                    <Play size={17} />
                    Analyze Speech
                  </>
                )}
              </button>

              <button
                className="secondary-button"
                onClick={resetAnalysis}
                disabled={loading}
              >
                <RefreshCw size={16} />
                Reset
              </button>
            </div>
          </div>

          <div className="panel result-panel">
            <div className="panel-heading">
              <div className="heading-icon">
                <HeartPulse size={20} />
              </div>
              <div>
                <h3>Analysis result</h3>
                <p>Classification output from the ML model</p>
              </div>
            </div>

            {!result ? (
              <div className="empty-result">
                <div className="empty-icon">
                  <ChartNoAxesCombined size={36} />
                </div>
                <h3>Awaiting analysis</h3>
                <p>
                  Upload a speech recording and select Analyze Speech
                  to view the results here.
                </p>
              </div>
            ) : (
              <div className="result-content">
                <div
                  className={`prediction-card ${
                    isDysarthria ? "prediction-alert" : "prediction-healthy"
                  }`}
                >
                  {isDysarthria ? (
                    <AlertCircle size={28} />
                  ) : (
                    <CheckCircle2 size={28} />
                  )}
                  <div>
                    <span>MODEL CLASSIFICATION</span>
                    <h2>{result.prediction}</h2>
                  </div>
                </div>

                <div className="score-section">
                  <div className="score-heading">
                    <span>Dysarthria model score</span>
                    <strong>
                      {(result.dysarthria_score * 100).toFixed(2)}%
                    </strong>
                  </div>
                  <div className="score-track">
                    <div
                      className="score-fill"
                      style={{
                        width: `${Math.min(
                          100,
                          Math.max(0, result.dysarthria_score * 100)
                        )}%`,
                      }}
                    />
                  </div>
                  <p>Classification threshold: {result.threshold}</p>
                </div>

                <div className="result-meta">
                  <div>
                    <span>MODEL</span>
                    <strong>{result.model}</strong>
                  </div>
                  <div>
                    <span>FILE</span>
                    <strong>{file?.name}</strong>
                  </div>
                </div>

                <div className="disclaimer">
                  <AlertCircle size={16} />
                  <p>
                    Experimental model output only. This result is not
                    a medical diagnosis.
                  </p>
                </div>
              </div>
            )}
          </div>
        </section>
        
        <section className="panel features-panel">
          <div className="section-title">
            <div>
              <p className="eyebrow">SIGNAL PROCESSING</p>
              <h3>Acoustic feature analysis</h3>
              <p>Detailed acoustic characteristics extracted from speech.</p>
              </div>
            <div className="heading-icon">
              <ChartNoAxesCombined size={21} />
            </div>
          </div>

  {!result ? (
    <div className="feature-empty">
      Acoustic feature visualisations will appear after analysis.
    </div>
  ) : (
    <div className="acoustic-analysis">

      <div className="feature-group">
        <h4>MFCC coefficients</h4>
        <p>Mean values of the 13 Mel-frequency cepstral coefficients.</p>

        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={mfccData}>
            <CartesianGrid strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="name" />
            <YAxis />
            <Tooltip />
            <Bar dataKey="mean" fill="#5277e8" radius={[5, 5, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>

        <h4 className="subheading">MFCC standard deviations</h4>

        <ResponsiveContainer width="100%" height={220}>
          <BarChart data={mfccData}>
            <CartesianGrid strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="name" />
            <YAxis />
            <Tooltip />
            <Bar dataKey="std" fill="#14a6a0" radius={[5, 5, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="feature-group">
        <h4>Pitch analysis</h4>
        <p>Fundamental frequency characteristics.</p>

        <div className="metric-grid">
          {pitchData.map((item) => (
            <div className="metric-card" key={item.label}>
              <span>{item.label}</span>
              <strong>
                {item.value == null
                  ? "N/A"
                  : `${item.value.toFixed(2)} ${item.unit}`}
              </strong>
            </div>
          ))}
        </div>
      </div>

      <div className="feature-group">
        <h4>Voice quality analysis</h4>
        <p>Measures related to vocal stability and harmonic structure.</p>

        <div className="metric-grid three-columns">
          {voiceQuality.map((item) => (
            <div className="metric-card" key={item.label}>
              <span>{item.label}</span>
              <strong>
                {item.value == null ? "N/A" : item.value.toFixed(5)}
              </strong>
            </div>
          ))}
        </div>
      </div>

      <p className="chart-note">
        These are extracted acoustic measurements. Their values are not
        diagnostic indicators on their own.
      </p>
    </div>
  )}
</section>

        <section className="panel history-panel">
          <div className="section-title">
            <div>
              <h3>Recent analysis</h3>
              <p>Your analysis history for this browser session.</p>
            </div>
            <Clock size={21} />
          </div>

          {history.length === 0 ? (
            <div className="feature-empty">
              No recordings analyzed yet.
            </div>
          ) : (
            <div className="history-list">
              {history.map((item) => (
                <div className="history-item" key={item.id}>
                  <FileAudio size={20} />
                  <div className="history-file">
                    <strong>{item.filename}</strong>
                    <span>{item.time}</span>
                  </div>
                  <span
                    className={`history-label ${
                      item.prediction === "Dysarthria"
                        ? "history-alert"
                        : "history-healthy"
                    }`}
                  >
                    {item.prediction}
                  </span>
                  <strong>{(item.score * 100).toFixed(2)}%</strong>
                </div>
              ))}
            </div>
          )}
        </section>

        <footer>
          <p>
            Vocalis · Experimental speech analysis platform · Not for
            clinical diagnosis
          </p>
        </footer>
      </main>
    </div>
  );
}

export default App;
