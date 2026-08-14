"""
Spectral path tracer with wavelength importance sampling
"""
# high level explanation:
# sample a wavelength to trace (using the importance sampling weight texture and PCG)
# trace the scene for intersections
# evaluate emission, reflectance and BSDF based on the "material"
# bounce a few more times.
# acucmulate the radiance for this wavelength into XYZ space
# convert to RGB render target just when we want to display to the screen.

from pathlib import Path

# only way to get it relative to the script without modules?
root = Path(__file__).parent
shader_path = (root / r"tracing_shader.wgsl").resolve().as_posix()
shader_source = open(shader_path, mode="r").read()

# each pixel
WORKGROUP_SIZE = (16, 16) # maybe get this from device limits?
# target texture is 512, 512

import numpy as np

import wgpu
from rendercanvas.auto import RenderCanvas, loop
from rendercanvas.utils.asyncs import sleep as async_sleep

# should hopefully speedup startup.. commented out for portability 
# from wgpu.backends.wgpu_native.extras import set_instance_extras
# set_instance_extras(backends=["Vulkan"])
# os.environ["WGPU_BACKEND_TYPE"] = "Vulkan"

from wgpu.utils.device import preconfigure_default_device
preconfigure_default_device("SpecIS", preferred_features={"texture-adapter-specific-format-features", "immediates"})

device = wgpu.get_default_device()

print(device.adapter.features) # because the prefferred is brga8 but that doesn't work as storage...
print(device.features)
canvas = RenderCanvas(size=(512, 512), title="spectral path tracer as compute $fps fps", update_mode="fastest", vsync=False)
context = canvas.get_wgpu_context()
render_texture_format = context.get_preferred_format(device.adapter).removesuffix("-srgb")
render_texture_format = "rgba8unorm" # forceoverwrite
print(render_texture_format)
context.configure(device=device, format=render_texture_format, usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_DST)

accum_texture_XYZ = device.create_texture(
    label="accumulation texture",
    size = (512, 512, 1),
    usage=wgpu.TextureUsage.STORAGE_BINDING | wgpu.TextureUsage.COPY_DST,
    format=wgpu.TextureFormat.rgba32float # hope they are the same?
)

display_staging_texture_RGB = device.create_texture(
    label="display staging RGB",
    size = (512, 512, 1),
    usage=wgpu.TextureUsage.STORAGE_BINDING | wgpu.TextureUsage.COPY_SRC,
    format=render_texture_format,
)

# four verticies, so we can just construct them later?
inv_r2 = 1/np.sqrt(2) # help the "compiler"?
tetrahedron = np.array([
    [  0,  1, -inv_r2, -99], # mid, back, low
    [  0, -1, -inv_r2, -99], # mid, front high
    [  1,  0,  inv_r2, -99], # right, mid, high
    [ -1,  0,  inv_r2, -99], # left, mid, high
], dtype=np.float32)

# because this is centered around zero... we can scale it!
tetrahedron *= 0.45 # scale
tetrahedron += np.array([-0.4, -0.3, -0.4, 0.0]) # translate

# (triangles, verticies, points), n, 3, 3
# will this be a padding nightmare? -> yes and I don't think we can avoid it without some packing
# TODO: back and front are not consistent... "front is" positive and "back" is negative??
verticies = np.array([
    # "ground plane" -> one triangle
    [
        [-1, -1, -1, -99], # left front
        [ 3, -1, -1, -99], # right front
        [-1,  3, -1, -99]  # left back
    ],
    # "top plane" -> same
    [
        [-1, -1,  1, -99],
        [-1,  3,  1, -99],
        [ 3, -1,  1, -99]
    ],
    # "'front' plane" -> one triangle again
    [
        [-1,  1, -1, -99],
        [ 3,  1, -1, -99],
        [-1,  1,  3, -99]
    ],
    # "left plane" -> one more triangle
    [
        [-1, -1, -1, -99], # front low
        [-1,  3, -1, -99], # back low
        [-1, -1,  3, -99]  # front high
    ],
    # "right plane" -> one more triangle
    [
        [ 1,  1, -1, -99], # back low
        [ 1, -3, -1, -99], # front low
        [ 1,  1,  3, -99]  # back high
    ],
    # "back wall" left open/transparent?
    # TODO
    [
        [-1, -1, -1, -99], # low left
        [-1, -1,  3, -99], # high left
        [ 3, -1, -1, -99]  # low right
    ],

    # "glass prims?" -> tetrahedron for efficiency
    tetrahedron[[0,1,3]], # "facing back"
    tetrahedron[[0,2,1]], # "facing front"
    tetrahedron[[0,3,2]], # "facing right"
    tetrahedron[[1,2,3]], # "facing left"
], dtype=np.float32)

print(f"{verticies.shape=}")

# TODO: load these from file or libraries. maybe save to file for caching?

from data_helpers import (
    emission_spectra,
    reflectance_spectra,
    refractive_index,
    matching_function,
    constant_spectra,
    matching_function_sum,
    spectral_shape
)

# technically should import these instead
def make_pdf(pdf_candidate):
    # TODO alternative use np.trapz(ys, xs) to get a closer integral.
    total = pdf_candidate.sum()
    return pdf_candidate/total

def make_cdf(ys):
    # TODO: the start becomes zero, so it's shifted in this direction.
    cum_sum = ys.cumsum()
    sum = cum_sum[-1] # last element should do -> or we do that above alreay!
    return (cum_sum / sum)

def make_inv_cdf(cdf, xs=spectral_shape.wavelengths):
    # 0..1 in the 421 spots
    new_xs = np.linspace(start=0, stop=1.0, num=xs.shape[0])
    return np.interp(new_xs, cdf, xs)

def setup_wavelenght_sampling(func):
    pdf = make_pdf(func)
    cdf = make_cdf(pdf)
    inv_cdf = make_inv_cdf(cdf)

    spectrum_data[12] = func
    spectrum_data[13] = pdf
    spectrum_data[14] = inv_cdf
    upload_data()
    clear_accumulation()


# (N, 421) now...
spectrum_data = np.array([
    # 0.5 grey wall
    reflectance_spectra("white 9.5 (.05 D)"),
    # "red"
    reflectance_spectra("red"),
    # "green"
    reflectance_spectra("green"),
    # "black"
    reflectance_spectra("blue"), # reflectance_spectra("neutral 5 (.70 D)"), # reflectance_spectra("black 2 (1.5 D)"), # real dark black?
    # "white" -> daylight like
    emission_spectra("D65"),# * 0.5,
    # emission_spectra("Thorn Kolor-rite") * 10.0,
    # emission_spectra("T8 Polylux 4000") * 8,

    # "glass" IoR
    refractive_index(page="soda-lime-clear"),
    # refractive_index(book="crystals", page="silicon"),  # * 2.0,# to make it more interesting?
    matching_function("x"),
    matching_function("y"),
    matching_function("z"),
    # sensor spectra/the eyes or monitor etc...
    constant_spectra(1.0), # for the mirror... -> and this one at index 1
    constant_spectra(0.0), # maybe for the glass? -> that should be at index 0
    reflectance_spectra("magenta"), # for the mirror...

    # placeholders...
    # wavelength sampling function #12u
    constant_spectra(1.0),
    # pdf #u13
    constant_spectra(1.0/spectral_shape.wavelengths.shape[0]),
    # inv_cfd #u14
    constant_spectra(1.0/spectral_shape.wavelengths.shape[0]).cumsum(),

], dtype=np.float32)

print(f"{spectrum_data.shape=}")

# (N, 5) -> since there is no overlap we should just have two spectra and interpret them based on the kind
materials = np.array([
    # kind, reflectance, emission, transmission, ior
    # "grey walls"
    [0, 0, 0, 0, 0],
    # "red" wall (left side)
    [0, 1, 0, 0, 0],
    # "green" wall (right side)
    [0, 2, 0, 0, 0],
    # "black" wall (behind the camera)
    [0, 3, 0, 0, 0],
    # "light"
    [2, 9, 4, 0, 0],
    # "glass"
    [1, 10, 0, 9, 5],
    # "mirror"
    [1, 9, 4, 0, 10],
    # magenta diffuse
    [0, 11, 0, 0, 0],
], dtype=np.uint32)
print(f"{materials.shape=}")

# TODO: rework too...

# https://numpy.org/doc/stable/user/basics.rec.html#structured-datatype-creation 
shapes_dtype = np.dtype([
    ('kind', np.uint32),
    ('material_id', np.uint32),
    ('tri_offset', np.uint32),
    ('tri_size', np.uint32),
    ('sphere_center', np.float32, (3,)), # could also wrap this once more into a sphere... so we could have side by side representations, likely not too bad.
    ('sphere_radius', np.float32),
])
# (N, 8) -> but you have to give it tuple of the records above...
shapes = np.array([
    # kind, material_id, tri_offset, tri_size, sphere(center: vec3f, radius: f32)
    # top, "front", bot
    (0x1, 0, 0, 3, (0.0, 0.0, 0.0), 0.0),
    # "red left wall"
    (0x1, 1, 3, 1, (0.0, 0.0, 0.0), 0.0),
    # "green right wall"
    (0x1, 2, 4, 1, (0.0, 0.0, 0.0), 0.0),
    # "black rear wall"
    (0x1, 3, 5, 1, (0.0, 0.0, 0.0), 0.0),
    # "top light sphere section",
    (0x0, 4, 0, 0, (0.0, 0.0, 1.0), 0.25),
    # "glass ball on the right" (mirror)
    (0x0, 5, 0, 0, (0.5, -0.4, -0.45), 0.35),
    # "glass tetrahedron"
    (0x1, 5, 6, 4, (0.0, 0.0, 0.0), 0.0),
    # "mirror ball in the rear" (mirror)
    (0x0, 6, 0, 0, (0.1, 0.6, -0.6), 0.4),
], dtype=shapes_dtype)
print(f"{shapes.shape=}, {shapes[0].dtype}")
print(shapes)


vert_buffer = device.create_buffer_with_data(
    data=verticies,
    label="vertex_buffer",
    usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
)

spectrum_texture = device.create_texture(
    label="spectrum atlas",
    size=(spectrum_data.shape[1], spectrum_data.shape[0], 1), # maybe wrong order...
    usage=wgpu.TextureUsage.COPY_DST | wgpu.TextureUsage.TEXTURE_BINDING,
    format=wgpu.TextureFormat.r32float,
)

device.queue.write_texture(
    destination=wgpu.TexelCopyTextureInfo(
        texture=spectrum_texture,
    ),
    data=spectrum_data,
    data_layout=wgpu.TexelCopyBufferLayout(
        bytes_per_row=4*spectrum_data.shape[1],
        rows_per_image=spectrum_data.shape[0]
    ),
    size=(spectrum_data.shape[1], spectrum_data.shape[0], 1) # why isn't this automatic or default?
)
spectrum_sampler = device.create_sampler(
    label="spectrum atlas sampler",
    # mag_filter="linear" -> needs to enable float32 filterable -.-
)

material_buffer = device.create_buffer_with_data(
    data=materials,
    label="material_buffer",
    usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST, # maybe uniform becasue we are just reading from it?
)

shape_buffer = device.create_buffer_with_data(
    data=shapes,
    label="shape_buffer",
    usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
)


shader = device.create_shader_module(
    label=shader_path,
    code=shader_source,
)

# because the auto layout doesn't work with immediates? currently... otherwise this whole block can be skipped
bind_group_layout = device.create_bind_group_layout(
    label="bind_group_layout",
    entries=[
        wgpu.structs.BindGroupLayoutEntry(
            binding=0,
            visibility=wgpu.ShaderStage.COMPUTE,
            storage_texture=wgpu.structs.StorageTextureBindingLayout(
                access=wgpu.StorageTextureAccess.read_write,
                format=accum_texture_XYZ.format,
            ),
        ),
        wgpu.structs.BindGroupLayoutEntry(
            binding=1,
            visibility=wgpu.ShaderStage.COMPUTE,
            buffer=wgpu.structs.BufferBindingLayout(
                type=wgpu.BufferBindingType.read_only_storage,
            )
        ),
        wgpu.structs.BindGroupLayoutEntry(
            binding=2,
            visibility=wgpu.ShaderStage.COMPUTE,
            texture=wgpu.structs.TextureBindingLayout(
                sample_type=wgpu.TextureSampleType.unfilterable_float,
            ),
        ),
        # not using the sampler... we have it manually for now

        wgpu.structs.BindGroupLayoutEntry(
            binding=4,
            visibility=wgpu.ShaderStage.COMPUTE,
            buffer=wgpu.structs.BufferBindingLayout(
                type=wgpu.BufferBindingType.read_only_storage,
            )
        ),
        wgpu.structs.BindGroupLayoutEntry(
            binding=5,
            visibility=wgpu.ShaderStage.COMPUTE,
            buffer=wgpu.structs.BufferBindingLayout(
                type=wgpu.BufferBindingType.read_only_storage,
            )
        ),
    ]
)


pipeline = device.create_compute_pipeline(
    layout=device.create_pipeline_layout(
        **wgpu.structs.PipelineLayoutDescriptor(
            label="tracing pipeline layout",
            bind_group_layouts=[bind_group_layout],
            immediate_size=4
        )
    ),
    compute={
        **wgpu.structs.ProgrammableStage(
            module=shader,
            entry_point="main",
        )
    }
)

pipeline_readout = device.create_compute_pipeline(
    layout=wgpu.AutoLayoutMode.auto,
    compute={
        **wgpu.structs.ProgrammableStage(
            module=shader,
            entry_point="readout",
        )
    }
)

bind_group = device.create_bind_group(
    layout=pipeline.get_bind_group_layout(0),
    entries=[
        wgpu.structs.BindGroupEntry(
            binding=0,
            resource=accum_texture_XYZ.create_view()
        ),
        wgpu.structs.BindGroupEntry(
            binding=1,
            resource=vert_buffer
        ),
        wgpu.structs.BindGroupEntry(
            binding=2,
            resource=spectrum_texture.create_view() #should also work with a texture directly -> .idl and .h differentiate here -.- -> https://github.com/pygfx/wgpu-py/issues/825
        ),
        # temporarily disabled (we might not need it at all?) beause sampling float32 in a compute shader isn't easy.
        # wgpu.structs.BindGroupEntry(
        #     binding=3,
        #     resource=spectrum_sampler
        # ),
        wgpu.structs.BindGroupEntry(
            binding=4,
            resource=material_buffer
        ),
        wgpu.structs.BindGroupEntry(
            binding=5,
            resource=shape_buffer
        ),
    ]
)

bind_group_readout = device.create_bind_group(
    layout=pipeline_readout.get_bind_group_layout(0),
    entries=[
        wgpu.structs.BindGroupEntry(
            binding=0,
            resource=accum_texture_XYZ.create_view()
        ),
        wgpu.structs.BindGroupEntry(
            binding=6,
            resource=display_staging_texture_RGB.create_view()
        )
    ]
)


def clear_accumulation():
    # either we write a small compute entry point for this
    # we could try the clear texture feature (but it's native only)
    # maybe just a write texture with 0s? -> seems to work...
    device.queue.write_texture(
        destination=wgpu.TexelCopyTextureInfo(
            texture=accum_texture_XYZ,
        ),
        data=np.zeros((accum_texture_XYZ.size[1], accum_texture_XYZ.size[0], 4), dtype=np.float32),
        data_layout=wgpu.TexelCopyBufferLayout(
            bytes_per_row=4*4*accum_texture_XYZ.size[0],
            rows_per_image=accum_texture_XYZ.size[0]
        ),
        size=accum_texture_XYZ.size # why isn't this automatic or default?
    )

    device.queue.submit([]) # finish this work?
    global num_samples
    num_samples = 0

# should we refactor to actualy python classes, we could keep a "changed" flag and only uplod those that have changed.
def upload_data(spectral_texture=spectrum_texture, materials_data=materials, shapes_data=shapes):
    device.queue.write_texture(
        destination=wgpu.TexelCopyTextureInfo(
            texture=spectral_texture,
        ),
        data=spectrum_data,
        data_layout=wgpu.TexelCopyBufferLayout(
            bytes_per_row=4*spectrum_data.shape[1],
            rows_per_image=spectrum_data.shape[0]
        ),
        size=(spectrum_data.shape[1], spectrum_data.shape[0], 1) # why isn't this automatic or default?
    )
    device.queue.write_buffer(
        buffer=material_buffer,
        buffer_offset=0,
        data=materials_data,
    )
    device.queue.write_buffer(
        buffer=shape_buffer,
        buffer_offset=0,
        data=shapes_data,
    )

    device.queue.submit([]) # finish this work?



dispatch_size_xy = (accum_texture_XYZ.size[0] // 16, accum_texture_XYZ.size[1] // 16)
# TODO: can we parameterize this with a sample count? like maybe workgroup.z?
def run_tracing(_num_samples=1):
    # print("start tracing")
    # TODO: maybe size or count or device?
    compute_encoder = device.create_command_encoder()
    compute_pass = compute_encoder.begin_compute_pass()
    compute_pass.set_pipeline(pipeline)
    compute_pass.set_bind_group(0, bind_group)
    compute_pass.set_immediates(range_offset=0, data=mouse_x, data_offset=0, data_size=mouse_x.nbytes)
    compute_pass.dispatch_workgroups(*dispatch_size_xy) # TODO: where do we learn these in the shader code?
    compute_pass.end()
    device.queue.submit([compute_encoder.finish()])
    return None #?

def copy_to_canvas():
    current_texture: wgpu.GPUTexture = context.get_current_texture()

    compute_encoder = device.create_command_encoder()
    compute_pass = compute_encoder.begin_compute_pass()
    compute_pass.set_pipeline(pipeline_readout)
    compute_pass.set_bind_group(0, bind_group_readout) # might not even need to reset these.
    compute_pass.dispatch_workgroups(*dispatch_size_xy)
    compute_pass.end()

    # better variant would bind the current texture into the staging slot and avoid this additional copy.
    copy_encoder = device.create_command_encoder()
    copy_encoder.copy_texture_to_texture(
        source=wgpu.structs.TexelCopyTextureInfo(
            texture=display_staging_texture_RGB,
        ),
        destination=wgpu.structs.TexelCopyTextureInfo(
            texture=current_texture,
        ),
        copy_size=(display_staging_texture_RGB.size) # should we min from both?
    )
    device.queue.submit([compute_encoder.finish() , copy_encoder.finish()])
    if num_samples % 1000 == 0:
        print(f"{num_samples=}")
    return None


# TODO init functions with the origianl values (maybe bound to r too?)

def set_material(shape_idx, material_idx):
    shapes[shape_idx]['material_id'] = material_idx
    upload_data()
    clear_accumulation()

def change_reflectance(material_idx, reflectance_key:str):
    spectra = reflectance_spectra(reflectance_key)
    materials[material_idx] = spectra
    upload_data()
    clear_accumulation()

def change_emission(material_idx, emission_key:str):
    spectra = emission_spectra(emission_key)
    spectrum_data[material_idx] = spectra
    upload_data()
    clear_accumulation()


# and then in the display function we just copy it to the current front texture?

# load "data" into buffers and read them from structs on the shader side

# trace the scene and accumulate

# tone mapping back into an RGB texture


# I also want something


# should this be tied to framerate? or do we just keep sampling and "interrupt" with a draw to the canvas at a given framerate?
# maybe we just do unlocked framerate and have the os handle it?
# @canvas.request_draw
def run_progressive():
    # so marimo seems to only run at like 8 fps... so if we do 50 samples per frame we still get okay performance.
    # but I have to tune this for my laptop to make sense...
    for _ in range(1):
        run_tracing()
        global num_samples
        num_samples += 1
    # canvas._stats.
    copy_to_canvas() # can this be done only when needed for refreshrate?


interesting_emissions = ["D65", "Thorn Kolor-rite", "T8 Polylux 4000", "FL9", 555]
current_interesting_emission_idx = 0

# start with something working at least...
setup_wavelenght_sampling(constant_spectra(1.0)) # -> this also triggers an upload

sampling_strategies = {
    "constant": constant_spectra(1.0),
    "matching function_sum": matching_function_sum(),
    "emission_spectrum": spectrum_data[4]
    }
current_sampling_strategy_idx = 0

# TODO: refactor to imgui
@canvas.add_event_handler("key_down")
def on_key_down(event):
    key = event["key"]
    if key == "r":
        print("resetting accumulation")
        clear_accumulation()
    if key == "e":
        # Cycle through interesting emission spectra
        global current_interesting_emission_idx
        current_interesting_emission_idx = (current_interesting_emission_idx + 1) % len(interesting_emissions)
        target_key = interesting_emissions[current_interesting_emission_idx]
        print(f"cycling emission spectra to {target_key}")
        change_emission(4, target_key)
    if key == "s":
        global current_sampling_strategy_idx
        current_sampling_strategy_idx = (current_sampling_strategy_idx + 1) % len(sampling_strategies)
        strategy_key = list(sampling_strategies.keys())[current_sampling_strategy_idx]
        target_strategy = sampling_strategies.get(strategy_key)
        print(f"changing strategy to {strategy_key}")
        setup_wavelenght_sampling(target_strategy)

mouse_x = np.array([0.0], dtype=np.float32)
# basic mouse rotation??
@canvas.add_event_handler("pointer_move")
def on_pointer_move(event):
    if 1 in event["buttons"]: # basically a pointer down?
        global mouse_x
        x = event["x"]
        mouse_x[0] = x
        clear_accumulation() # reset the accumulation when we move the camera

# solution from https://github.com/pygfx/rendercanvas/pull/89 but the performance is much worse.
num_samples = 0
async def run_progressive_async():
    global num_samples
    while True:
        run_tracing()
        num_samples += 1
        await async_sleep(0.00001) #allow other tasks to maybe do their job

# canvas.request_draw(copy_to_canvas)
# loop.add_task(run_progressive_async) # so it's connected I guess.
canvas.request_draw(run_progressive)

if __name__ == "__main__":
    loop.run()
    # TODO: can we watch the shader file and hot reload the shader compilation and compute on changes/saves?
