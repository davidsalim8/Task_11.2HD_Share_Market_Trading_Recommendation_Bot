from pathlib import Path
import tempfile

try:
    import azure.cognitiveservices.speech as speechsdk
except ImportError:
    speechsdk = None

# Put your Azure Speech values here.
AZURE_SPEECH_KEY = "PASTE_KEY_HERE"
AZURE_SPEECH_REGION = "eastus2"
AZURE_SPEECH_LANGUAGE = "en-AU"
AZURE_SPEECH_VOICE = "en-AU-WilliamNeural"


def speech_to_text(audio_bytes):
    if speechsdk is None:
        return ""

    if not AZURE_SPEECH_KEY:
        return ""

    speech_config = speechsdk.SpeechConfig(subscription=AZURE_SPEECH_KEY,region=AZURE_SPEECH_REGION)
    speech_config.speech_recognition_language = AZURE_SPEECH_LANGUAGE
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    audio_path = temp_file.name

    try:
        temp_file.write(audio_bytes)
        temp_file.close()
        audio_config = speechsdk.audio.AudioConfig(filename=audio_path)
        recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config,audio_config=audio_config)

        result = recognizer.recognize_once_async().get()

        if result.reason == speechsdk.ResultReason.RecognizedSpeech:
            return result.text
        return ""

    finally:
        try:
            Path(audio_path).unlink(missing_ok=True)
        except PermissionError:
            pass


def text_to_speech(text):
    if speechsdk is None:
        return None

    if not AZURE_SPEECH_KEY:
        return None

    if not text:
        return None

    speech_config = speechsdk.SpeechConfig(subscription=AZURE_SPEECH_KEY, region=AZURE_SPEECH_REGION)

    speech_config.speech_synthesis_voice_name = AZURE_SPEECH_VOICE

    # Return audio as WAV bytes instead of saving to a temporary file
    speech_config.set_speech_synthesis_output_format(speechsdk.SpeechSynthesisOutputFormat.Riff16Khz16BitMonoPcm)

    synthesizer = speechsdk.SpeechSynthesizer(speech_config=speech_config, audio_config=None)

    result = synthesizer.speak_text_async(text).get()

    if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
        return result.audio_data

    return None