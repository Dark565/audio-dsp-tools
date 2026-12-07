---------
Audio DSP scripts.

This repository contains small scripts for experimenting with audio spectral information.

- phase_inject.py:  Builds output audio from input A and B where the phase of output is taken from A and spectral amplitudes from B
                    This allows for vocoder-like results with the harmonic "color" of one audio being "injected" on top of the temporal information
										taken from a different audio.
