#!/usr/bin/env python3

"""
This script is used to construct audio from 2 input audio files A and B,
where the phase of the output audio is taken from the file A,
and the amplitude is taken from the file B.
"""

from typing import List, Tuple, NamedTuple, Type
import sys
import warnings
import argparse
import numpy
import scipy
import soundfile

class UnexpectedAudioError(BaseException):
    pass

def show_info(msg: str) -> None:
    print(msg, file=sys.stderr)

def mix_stereo_to_mono(stereo_smp: numpy.ndarray[numpy.float32]) -> numpy.ndarray[numpy.float32]:
    return (stereo_smp[:,0] + stereo_smp[:,1]) / 2.0

def extend_mono_to_stereo(mono_smp: numpy.ndarray[numpy.float32]) -> numpy.ndarray[numpy.float32]:
    return numpy.concatenate((mono_smp[:,0], mono_smp[:,0]), axis=1)

def load_mono_from_file(filename: str, rate: int) -> numpy.ndarray[numpy.float32]:
    loaded_data = soundfile.read(filename, dtype = 'int32')

    input_samplerate = loaded_data[1]

    # Must be appropriately scaled
    loaded_audio: numpy.ndarray[numpy.float32] = (loaded_data[0] / 0xffffffff).astype(numpy.float32)

    expected_sample_count = loaded_audio.shape[0] * rate // input_samplerate
    if expected_sample_count != loaded_audio.shape[0]:
        show_info("Resampling {} from {} to {}".format(filename, input_samplerate, rate))
        loaded_audio = scipy.signal.resample(loaded_audio, expected_sample_count)

    if loaded_audio.shape[1] > 2:
        raise UnexpectedAudioError("More channels than expected: {} vs 1 or 2".format(len(loaded_audio.shape[1])))
    elif loaded_audio.shape[1] == 2:
        show_info("Reducing stereo to mono for {}".format(filename))
        return mix_stereo_to_mono(loaded_audio)
    elif loaded_audio.shape[1] == 1:
        return loaded_audio
    else:
        raise UnexpectedAudioError("Received 0 channels for {}".format(filename))

def write_mono_samples(
    out_filename: str,
    samples: numpy.ndarray[numpy.float32],
    sample_rate: int) -> None:
    soundfile.write(out_filename, samples, samplerate = sample_rate)

class PreparedSmp(NamedTuple):
    prepared_phase: numpy.ndarray[numpy.float32]
    prepared_amp: numpy.ndarray[numpy.float32]

def prepare_phase_and_amplitude_samples(
    phase_smp: numpy.ndarray[numpy.float32],
    amp_smp: numpy.ndarray[numpy.float32]) -> PreparedSmp:
    """ Prepare phase and amp data for processing.
    Amp samples are fit to the length of phase samples.
    If there is too little amp samples, it's padded with 0,
    otherwise it's cut to fit.
    """
    prepared_amp_smp = amp_smp
    prepared_phase_smp = phase_smp

    if amp_smp.shape[0] > phase_smp.shape[0]:
        show_info("Amp audio has more samples than the phase audio. Cutting to fit")
        prepared_amp_smp = amp_smp[:len(phase_smp)]
    elif amp_smp.shape[0] < phase_smp.shape[0]:
        show_info("Amp audio has less samples than the phase audio. Padding with zeros")
        prepared_amp_smp = numpy.concatenate((amp_smp, numpy.zeros(shape=(len(phase_smp) - len(amp_smp)))))

    return PreparedSmp(
        prepared_amp = prepared_amp_smp,
        prepared_phase = prepared_phase_smp
    )

def calculate_complex_amps[CT = numpy.complex64, RT = numpy.float32](
    complex_array: numpy.ndarray[CT],
    outtype: Type[RT] = numpy.float32) -> numpy.ndarray[numpy.float32]:
    #
    return numpy.astype(numpy.sqrt(numpy.real(complex_array)**2 + numpy.imag(complex_array)**2), outtype)

def inject_spectral_amplitude(
    phase_fft: numpy.ndarray[numpy.complex64],
    amp_fft: numpy.ndarray[numpy.complex64]) -> numpy.ndarray[numpy.complex64]:
    #
    amp_freq_amps = calculate_complex_amps(complex_array = amp_fft)
    phase_freq_amps = calculate_complex_amps(complex_array = phase_fft)

    # We add an infinitesimal value to avoid division by 0
    phase_freq_amps += 1e-6

    phase_unit_vecs = phase_fft / phase_freq_amps

    # Now we inject the amplitudes of amp_fft
    result = amp_freq_amps * phase_unit_vecs
    result[0] = amp_fft[0]

    return result

def construct_waveform(
    phase_smp: numpy.ndarray[numpy.float32],
    amp_smp: numpy.ndarray[numpy.float32]) -> numpy.ndarray[numpy.float32]:
    """ Construct waveform with spectral amplitude of amp_smp and
    spectral phase of phase_smp.
    """
    amp_fft = numpy.fft.rfft(amp_smp)
    phase_fft = numpy.fft.rfft(phase_smp)

    modified_spectrum = inject_spectral_amplitude(
        phase_fft = phase_fft,
        amp_fft = amp_fft
    )

    return numpy.fft.irfft(modified_spectrum).astype(numpy.float32)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('PHASE_FILE', type=str, help="The audio file to take the phase from")
    parser.add_argument('AMP_FILE', type=str, help="The audio file to take the amplitude from")
    parser.add_argument('OUT_FILE', type=str, help="The output audio file")
    parser.add_argument('--rate', type=int, default=48000, help="The output samplerate")

    opts = parser.parse_args()

    phase_smp = load_mono_from_file(opts.PHASE_FILE, rate = opts.rate)
    amp_smp = load_mono_from_file(opts.AMP_FILE, rate = opts.rate)

    prepared_phase, prepared_amp = prepare_phase_and_amplitude_samples(
        phase_smp = phase_smp,
        amp_smp = amp_smp
    )

    # Now we perform the fourier transformation
    constructed_waveform = construct_waveform(
        phase_smp = prepared_phase,
        amp_smp = prepared_amp
    )

    write_mono_samples(
        out_filename = opts.OUT_FILE,
        samples = constructed_waveform,
        sample_rate = opts.rate
    )

if __name__ == '__main__':
    main()
    
