import { useRef, useState, useCallback, useEffect } from 'react';
import Webcam from 'react-webcam';
import axios from 'axios';
import { Play, Delete, RotateCcw, Space } from 'lucide-react';

const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:5000';

function App() {
  const webcamRef = useRef(null);
  const [predictedLetter, setPredictedLetter] = useState('');
  const [confidence, setConfidence] = useState(0);
  const [buffer, setBuffer] = useState({ current_word: '', sentence: '', history: [] });
  const [suggestions, setSuggestions] = useState([]);
  const [isPredicting] = useState(true);

  // Poll for sign language prediction
  const captureAndPredict = useCallback(async () => {
    if (!isPredicting || !webcamRef.current) return;

    const imageSrc = webcamRef.current.getScreenshot();
    if (!imageSrc) return;

    try {
      const res = await axios.post(`${API_URL}/predict`, { image: imageSrc });
      setPredictedLetter(res.data.predicted_letter);
      setConfidence(res.data.confidence);
    } catch (err) {
      console.error("Prediction error:", err);
    }
  }, [isPredicting]);

  useEffect(() => {
    const intervalId = setInterval(captureAndPredict, 1000); // 1 FPS to avoid overloading the backend
    return () => clearInterval(intervalId);
  }, [captureAndPredict]);

  // Fetch suggestions
  const fetchSuggestions = async (text) => {
    try {
      const res = await axios.post(`${API_URL}/suggest`, { text });
      setSuggestions(res.data.suggestions || []);
    } catch (err) {
      console.error("Suggestion error:", err);
    }
  };

  // Buffer operations
  const updateBuffer = async (action, letter = '') => {
    try {
      const res = await axios.post(`${API_URL}/buffer`, { action, letter });
      setBuffer(res.data);
      if (['space', 'backspace', 'clear'].includes(action)) {
        fetchSuggestions(res.data.sentence);
      }
    } catch (err) {
      console.error("Buffer error:", err);
    }
  };

  // Keyboard shortcut or manual append
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.code === 'Space') {
        e.preventDefault();
        updateBuffer('space');
      } else if (e.code === 'Backspace') {
        updateBuffer('backspace');
      } else if (e.code === 'Enter') {
        if (predictedLetter && predictedLetter !== 'Space' && predictedLetter !== 'Nothing') {
          updateBuffer('append', predictedLetter);
        } else if (predictedLetter === 'Space') {
          updateBuffer('space');
        }
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [predictedLetter]);

  // Auto-append when a letter is held for a while (Optional feature, currently manual via Enter)
  // Or just rely on the user to press a button. Let's provide a button for manual append.
  const handleAppend = () => {
    if (predictedLetter === 'Space') {
      updateBuffer('space');
    } else if (predictedLetter === 'Nothing') {
      // Do nothing
    } else {
      updateBuffer('append', predictedLetter);
    }
  };

  // Text to speech
  const handleSpeak = async () => {
    const textToSpeak = buffer.sentence + (buffer.current_word ? ' ' + buffer.current_word : '');
    if (!textToSpeak) return;

    try {
      const res = await axios.post(`${API_URL}/speak`, { text: textToSpeak }, { responseType: 'blob' });
      // The API replies with JSON instead of audio when server TTS is unavailable
      if (!res.data.type.startsWith('audio')) throw new Error('Server TTS unavailable');
      const audioUrl = URL.createObjectURL(res.data);
      const audio = new Audio(audioUrl);
      audio.play();
    } catch (err) {
      console.error("TTS error (fallback to browser TTS):", err);
      const utterance = new SpeechSynthesisUtterance(textToSpeak);
      window.speechSynthesis.speak(utterance);
    }
  };

  const handleSuggestionClick = (word) => {
    // Current behavior: append space, then the word, then space
    updateBuffer('space'); // commit current word if any
    
    // We would need a custom backend endpoint to append a full word, 
    // or just send letters. For simplicity, let's append letter by letter then space.
    const appendWord = async () => {
      for (const char of word) {
        await updateBuffer('append', char.toUpperCase());
      }
      await updateBuffer('space');
    };
    appendWord();
  };

  return (
    <div className="min-h-screen bg-gray-900 text-white flex flex-col items-center py-8 font-sans">
      <h1 className="text-4xl font-bold mb-6 tracking-wide text-transparent bg-clip-text bg-gradient-to-r from-teal-400 to-blue-500">
        Sign Language to Text
      </h1>

      <div className="flex flex-col lg:flex-row gap-8 w-full max-w-6xl px-4">
        {/* Left Side: Camera & Current Prediction */}
        <div className="flex-1 flex flex-col gap-4">
          <div className="relative rounded-2xl overflow-hidden shadow-[0_0_20px_rgba(45,212,191,0.3)] bg-gray-800 border-4 border-gray-700">
            <Webcam
              audio={false}
              ref={webcamRef}
              screenshotFormat="image/jpeg"
              videoConstraints={{ width: 640, height: 480, facingMode: "user" }}
              className="w-full h-auto object-cover"
            />
            {/* Overlay Prediction */}
            <div className="absolute top-4 right-4 bg-black/60 backdrop-blur-md px-6 py-4 rounded-xl border border-gray-600 flex flex-col items-center">
              <span className="text-gray-300 text-sm uppercase tracking-wider">Detected</span>
              <span className="text-5xl font-extrabold text-teal-400 my-1">{predictedLetter || '-'}</span>
              <span className="text-sm text-gray-400">{confidence > 0 ? `${confidence}%` : ''}</span>
            </div>
            
            {/* Auto/Manual Toggle - Just visual for now */}
            <div className="absolute bottom-4 left-4 bg-black/60 backdrop-blur-md px-4 py-2 rounded-lg border border-gray-600 flex items-center gap-2 text-sm">
               <div className={`w-3 h-3 rounded-full ${isPredicting ? 'bg-green-500 animate-pulse' : 'bg-red-500'}`}></div>
               {isPredicting ? 'Live Tracking' : 'Paused'}
            </div>
          </div>

          <div className="flex justify-center">
             <button 
                onClick={handleAppend}
                className="w-full py-4 bg-gradient-to-r from-teal-500 to-blue-600 hover:from-teal-400 hover:to-blue-500 rounded-xl font-bold text-lg shadow-lg active:scale-95 transition-all"
             >
                Commit Letter (or press Enter)
             </button>
          </div>
        </div>

        {/* Right Side: Text Output & Controls */}
        <div className="flex-1 flex flex-col gap-6">
          
          {/* Text Output Area */}
          <div className="flex-1 bg-gray-800 rounded-2xl p-6 shadow-xl border border-gray-700 flex flex-col">
            <h2 className="text-gray-400 text-sm uppercase tracking-widest mb-4">Transcription</h2>
            
            <div className="flex-1 text-3xl font-light leading-relaxed">
              <span className="text-gray-100">{buffer.sentence}</span>
              {buffer.sentence && buffer.current_word && <span className="mx-2 text-gray-500"></span>}
              <span className="text-teal-400 font-semibold border-b-2 border-teal-400/50 pb-1">
                {buffer.current_word}
                <span className="animate-pulse">|</span>
              </span>
            </div>

            {/* Next Word Suggestions */}
            <div className="mt-6 flex flex-col gap-2">
              <span className="text-gray-500 text-xs uppercase">Suggestions</span>
              <div className="flex flex-wrap gap-2">
                {suggestions.length > 0 ? suggestions.map((word, idx) => (
                  <button
                    key={idx}
                    onClick={() => handleSuggestionClick(word)}
                    className="px-4 py-2 bg-gray-700 hover:bg-gray-600 rounded-lg text-sm transition-colors border border-gray-600"
                  >
                    {word}
                  </button>
                )) : (
                  <span className="text-gray-600 text-sm italic">Keep typing for suggestions...</span>
                )}
              </div>
            </div>
          </div>

          {/* Controls */}
          <div className="grid grid-cols-4 gap-3">
            <button onClick={() => updateBuffer('space')} className="col-span-2 py-3 bg-gray-700 hover:bg-gray-600 rounded-xl flex items-center justify-center gap-2 transition-colors">
              <Space size={20} /> Space
            </button>
            <button onClick={() => updateBuffer('backspace')} className="col-span-1 py-3 bg-gray-700 hover:bg-red-900/50 hover:text-red-400 rounded-xl flex items-center justify-center gap-2 transition-colors">
              <Delete size={20} />
            </button>
            <button onClick={() => updateBuffer('clear')} className="col-span-1 py-3 bg-gray-700 hover:bg-red-900/50 hover:text-red-400 rounded-xl flex items-center justify-center gap-2 transition-colors">
              <RotateCcw size={20} />
            </button>
          </div>

          <button 
            onClick={handleSpeak} 
            className="w-full py-4 bg-teal-500 hover:bg-teal-400 text-gray-900 rounded-xl flex items-center justify-center gap-3 font-bold text-lg shadow-[0_0_15px_rgba(20,184,166,0.4)] transition-all active:scale-95"
          >
            <Play size={24} fill="currentColor" /> Speak Text
          </button>

        </div>
      </div>
    </div>
  );
}

export default App;
