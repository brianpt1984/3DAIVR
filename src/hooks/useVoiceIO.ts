import { useCallback, useEffect, useRef, useState } from 'react';
import type { VoicePhase } from '../shared/types';

interface SpeechRecognitionAlternativeLike {
  transcript: string;
}

interface SpeechRecognitionResultLike {
  isFinal: boolean;
  0: SpeechRecognitionAlternativeLike;
}

interface SpeechRecognitionEventLike {
  resultIndex?: number;
  results: ArrayLike<SpeechRecognitionResultLike>;
}

interface SpeechRecognitionErrorEventLike {
  error?: string;
}

interface SpeechRecognitionLike {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((e: SpeechRecognitionEventLike) => void) | null;
  onerror: ((e: SpeechRecognitionErrorEventLike) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

export interface VoiceCallbacks {
  onSpeechBoundary?: () => void;
}

export interface VoiceIOState {
  speechInputSupported: boolean;
  speechOutputSupported: boolean;
  listening: boolean;
  speaking: boolean;
  voicePhase: VoicePhase;
  interimTranscript: string;
  speakReplies: boolean;
  autoSendVoice: boolean;
  voiceError: string | null;
  toggleListening: (
    onInterim: (text: string) => void,
    onFinal: (text: string) => void,
  ) => void;
  setSpeakReplies: (enabled: boolean) => void;
  setAutoSendVoice: (enabled: boolean) => void;
  speakText: (text: string, force?: boolean) => void;
  stopSpeaking: () => void;
  clearVoiceError: () => void;
}

export function useVoiceIO(callbacks?: VoiceCallbacks): VoiceIOState {
  const [listening, setListening] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [interimTranscript, setInterimTranscript] = useState('');
  const [speakReplies, setSpeakReplies] = useState(true);
  const [autoSendVoice, setAutoSendVoice] = useState(true);
  const [voiceError, setVoiceError] = useState<string | null>(null);

  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);
  const boundaryCbRef = useRef(callbacks?.onSpeechBoundary);
  boundaryCbRef.current = callbacks?.onSpeechBoundary;
  const fallbackPulseTimerRef = useRef<number | null>(null);

  const SpeechRecognitionCtor =
    typeof window !== 'undefined'
      ? ((window as unknown as Record<string, unknown>).SpeechRecognition ||
          (window as unknown as Record<string, unknown>).webkitSpeechRecognition)
      : undefined;

  const speechInputSupported = Boolean(SpeechRecognitionCtor);
  const speechOutputSupported =
    typeof window !== 'undefined' && 'speechSynthesis' in window;

  const clearFallbackPulse = useCallback(() => {
    if (fallbackPulseTimerRef.current !== null) {
      window.clearInterval(fallbackPulseTimerRef.current);
      fallbackPulseTimerRef.current = null;
    }
  }, []);

  const stopSpeaking = useCallback(() => {
    clearFallbackPulse();
    if (speechOutputSupported) {
      window.speechSynthesis.cancel();
    }
    setSpeaking(false);
  }, [clearFallbackPulse, speechOutputSupported]);

  useEffect(() => {
    return () => {
      recognitionRef.current?.stop();
      clearFallbackPulse();
      if (speechOutputSupported) {
        window.speechSynthesis.cancel();
      }
    };
  }, [clearFallbackPulse, speechOutputSupported]);

  const toggleListening = useCallback(
    (onInterim: (text: string) => void, onFinal: (text: string) => void) => {
      if (!SpeechRecognitionCtor) {
        setVoiceError('Web Speech voice recognition is not supported in this browser.');
        return;
      }

      if (listening) {
        recognitionRef.current?.stop();
        setListening(false);
        setInterimTranscript('');
        return;
      }

      // Stop TTS playback while user starts speaking so microphone doesn't capture companion audio
      stopSpeaking();
      setVoiceError(null);

      const Ctor = SpeechRecognitionCtor as new () => SpeechRecognitionLike;
      const rec = new Ctor();
      rec.continuous = false;
      rec.interimResults = true;
      rec.lang = 'en-US';

      rec.onresult = (event) => {
        let interim = '';
        let finalText = '';
        for (let i = event.resultIndex ?? 0; i < event.results.length; i++) {
          const res = event.results[i];
          const chunk = res[0]?.transcript ?? '';
          if (res.isFinal) {
            finalText += chunk;
          } else {
            interim += chunk;
          }
        }

        if (interim.trim()) {
          setInterimTranscript(interim.trim());
          onInterim(interim.trim());
        }

        if (finalText.trim()) {
          setInterimTranscript('');
          onFinal(finalText.trim());
        }
      };

      rec.onerror = (evt) => {
        setListening(false);
        setInterimTranscript('');
        if (evt.error === 'not-allowed') {
          setVoiceError('Microphone access was blocked. Allow microphone permission to use voice input.');
        } else if (evt.error && evt.error !== 'no-speech' && evt.error !== 'aborted') {
          setVoiceError(`Voice recognition error: ${evt.error}`);
        }
      };

      rec.onend = () => {
        setListening(false);
        setInterimTranscript('');
      };

      recognitionRef.current = rec;
      setListening(true);
      try {
        rec.start();
      } catch {
        setListening(false);
        setVoiceError('Unable to start microphone capture.');
      }
    },
    [SpeechRecognitionCtor, listening, stopSpeaking],
  );

  const speakText = useCallback(
    (text: string, force: boolean = false) => {
      if ((!speakReplies && !force) || !speechOutputSupported) return;
      const clean = text.replace(/[#*`>_]/g, '').replace(/\s+/g, ' ').trim();
      if (!clean) return;

      try {
        clearFallbackPulse();
        window.speechSynthesis.cancel();

        const utterance = new SpeechSynthesisUtterance(clean.slice(0, 900));
        utterance.rate = 1.03;
        utterance.pitch = 1.0;

        // Prefer a clear English voice when available
        const voices = window.speechSynthesis.getVoices?.() ?? [];
        const preferred =
          voices.find((v) => /en[-_](US|GB)/i.test(v.lang) && /Google|Samantha|Natural|Neural/i.test(v.name)) ||
          voices.find((v) => /^en/i.test(v.lang));
        if (preferred) {
          utterance.voice = preferred;
        }

        let boundaryFired = false;

        utterance.onstart = () => {
          setSpeaking(true);
          boundaryCbRef.current?.();
          // Gentle cadence sync fallback for browsers where onboundary doesn't emit for local voices
          fallbackPulseTimerRef.current = window.setInterval(() => {
            if (!boundaryFired) {
              boundaryCbRef.current?.();
            }
          }, 260);
        };

        utterance.onboundary = () => {
          boundaryFired = true;
          boundaryCbRef.current?.();
        };

        utterance.onend = () => {
          clearFallbackPulse();
          setSpeaking(false);
        };

        utterance.onerror = () => {
          clearFallbackPulse();
          setSpeaking(false);
        };

        window.speechSynthesis.speak(utterance);
      } catch {
        clearFallbackPulse();
        setSpeaking(false);
      }
    },
    [clearFallbackPulse, speakReplies, speechOutputSupported],
  );

  const voicePhase: VoicePhase = listening
    ? 'listening'
    : speaking
      ? 'speaking'
      : 'silent';

  return {
    speechInputSupported,
    speechOutputSupported,
    listening,
    speaking,
    voicePhase,
    interimTranscript,
    speakReplies,
    autoSendVoice,
    voiceError,
    toggleListening,
    setSpeakReplies,
    setAutoSendVoice,
    speakText,
    stopSpeaking,
    clearVoiceError: () => setVoiceError(null),
  };
}
