# Spectral Importance Sampling

A small path tracer I wrote for an exam presentation. The goal was to explain importance sampling on the example of spectral rendering.

It's written in less than a week, mostly combining code snippets from other projects.
Fully done in python based on wgpu and rendercanvas. With spectral data from [refractive index](https://refractiveindex.info/) and [colour-science](https://github.com/colour-science/colour).

This repository does not contain my interactive slides I made for the presentation, perhaps that becomes a blogpost one day.

## How to run

obtain dependencies
```sh
pip install wgpu rendercanvas glfw refractiveindex colour-science
```

<!-- (TODO: pyproject.toml) -->
run the `tracer.py` script (it imports from the `data_helpers.py` library so you also need that)

```sh
python tracer.py
```
It's probably slow on the first attempt because the spectral data has to be downloaded.
On my laptop I get ~40fps and 150fps when plugged in. ~1200fps with an A750

![after around 29k samples](./sample29k.png)


## Controls
* `r` resets accumulation
* `e` cycles emission spectra
* `s` cycles sampling strategies
* mouse to orbit in one axis

## Web demo
should maybe work in pyodide, but a few changes need to be made.


# license
the code is distributed as Apache 2.0 with no patents extension. I tried my best to indicate where I have taken other snippets from. The spectral data is licensed according to their sources, it's not part of this repository.

## Further reading
* [Series of blog posts on spectral path tracing](https://momentsingraphics.de/SpectralRendering1Spectra.html)
* [WebGPU sample for a path tracer](https://webgpu.github.io/webgpu-samples/?sample=cornell)
* [spectral path tracer in a Shadertoy](https://www.shadertoy.com/view/4s3cRr)
* [PBR-book chapter on spectral rendering](https://www.pbr-book.org/4ed/Radiometry,_Spectra,_and_Color/Representing_Spectral_Distributions)
