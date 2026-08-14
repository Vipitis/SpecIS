struct Ray {
    origin: vec3f,
    dir: vec3f,
    wavelength: f32, // sorta static and could be external too... not sure if we make this uniform
    throughput: f32 // would this be stored here in a compute shader too?
}

fn ray_at(ray: Ray, t: f32) -> vec3f { return ray.origin + (t * ray.dir); }

// maybe model after interaction.cuh
struct Intersection {
    normal: vec3f, // maybe that is something the model knows -> we should know during the intersection (model or world space?)
    t: f32,
    incoming_dir: vec3f,
    material_ptr: u32, // could or should be pointer -> https://www.w3.org/TR/WGSL/#ref-ptr-types lot's to read.
    world_pos: vec3f,
    valid: bool, // awful for alignment... maybe we fix it by hand.
}

// awful af.
fn null_intersection() -> Intersection {
    return Intersection(
        vec3f(1, 0, 0),
        0.0,
        vec3f(0.0, 0.0, 1.0),
        0u,
        vec3f(0.0),
        false,
    );
}

struct Spectrum {
    // linear normalization of the texture into some specific range.
    // low: u32, -> globally defined the same for simplicity.
    // high: u32,
    texture_row: u32, // or a pointer to the texture atlas? some bindless buffer maybe? -> no pointers in structs
}

// should be helpful eventually.
fn null_spectrum() -> Spectrum {
    return Spectrum(0u);
}

// enum kinda thing, would prefer to have these synced between python and wgsl (maybe override constants, or string manipulation?)
const MAT_DIFFUSE = 0x0u;
const MAT_DIELECTRIC = 0x1u;
const MAT_EMISSIVE = 0x2u;
struct Material {
    kind: u32,
    reflactance: Spectrum, // like a texture ID for this spectrum (where metadata?)
    emission: Spectrum,
    // roughness vec2f (should we do non diffuse?)
    // these are for glass type dialectrics?
    transmission: Spectrum, // TODO: is this actually the extinction coefficient? if so, we can pack this representation as two pointers...
    ior: Spectrum,
}

fn null_material() -> Material{
    return Material(MAT_DIFFUSE,
        null_spectrum(),
        null_spectrum(),
        null_spectrum(),
        null_spectrum(),
    );
}

// IoR and transmission spectrum for a material subtype?

// unused
struct Light {
    intensity: f32, // spectra are not normalized, so???
    emission_ptr: Spectrum,
    // position: vec3f, // maybe direction?
    // shape/model
}

// shapes and geometry?... will we have a hierachy for them?
struct Triangle {
    // right hand rule for orientation and normal?
    verticies: array<vec3f, 3>, // any reason to have this a mat3x3?
}

// AABB? -> only an optimization I think we can skip.
// struct AABB {
//     x: vec2f, //min, max
//     y: vec2f,
// }

struct Sphere {
    center: vec3f,
    radius: f32,
}

// enum again
const SHAPE_SPHERE = 0x0u;
const SHAPE_MESH = 0x1u;
struct Shape {
    kind: u32,
    material_idx: u32, // ptr<storage, Material, read>, // exactly one material per shape.
    tri_offset: u32,
    tri_size: u32, // -> if 0 it should be a sphere... so maybe that works?
    sphere: Sphere // another array hidden here?
    // bounding_box: AABB, // can be constructed from the known mesh (or sphere?)
}

// plane for walls or can we just use a AABB for our box?
// do we need a BLAS and some TAS?

// can I take a global array here?
fn trace_scene(ray: Ray, cull_backface:bool) -> Intersection {

    var res: Intersection = null_intersection();
    res.t = 999.0; // maybe max or inf or something. but I have a bool for valid so that shouldn't be needed

    for (var i= 0u; i < arrayLength(&scene_shapes); i++){
        var shape: Shape = scene_shapes[i];
        var hit : Intersection = intersect_shape(ray, shape, cull_backface);
        if (hit.valid && (hit.t < res.t)){
            res = hit;
            res.material_ptr = shape.material_idx;
        }
    }
    return res;
}

// just iterate through all triangles of this shape and return the closest (possible invalid) intersection
fn ray_mesh_intersection(ray: Ray, mesh: Shape, cull_backfaces: bool) -> Intersection {
    var res: Intersection = null_intersection();
    res.t = 999.0;

    let cull_backface = cull_backfaces && materials[mesh.material_idx].kind != MAT_DIELECTRIC; // don't try backface culling on transmissives

    for (var i = 0u; i < mesh.tri_size; i++){
        var hit : Intersection = ray_triangle_intersection(ray, scene_tris[mesh.tri_offset + i]);
        if (hit.valid && (hit.t < res.t) && (((dot(ray.dir, hit.normal) < 0.0) || !cull_backface))){
            res = hit;
        }
    }
    return res;
}

// call the correct function based on the shape kind
fn intersect_shape(ray: Ray, shape: Shape, cull_backfaces: bool) -> Intersection {
    switch (shape.kind){
        case SHAPE_SPHERE: {
            return ray_sphere_intersection(ray, shape.sphere);
        }
        case SHAPE_MESH: {
            return ray_mesh_intersection(ray, shape, cull_backfaces);
        }
        default: {
            return null_intersection(); // really shouldn't happen tho
        }
    }
}

// we can adjust these eventually. but this should work for now.
// ASTME308 ?
const BAND_LOW = 360.0;
const BAND_HIGH = 780.0;

fn eval_spectrum(spectrum: Spectrum, wavelength: f32) -> f32{
    const bandwidth: f32 = BAND_HIGH - BAND_LOW; // ~500
    let band_resolution = textureDimensions(spectrum_texture).x;
    let band_mapping = bandwidth / f32(band_resolution);
    let sampling_x = ((wavelength - BAND_LOW) / band_mapping);

    let val_l = textureLoad(spectrum_texture, vec2u(u32(sampling_x), spectrum.texture_row), 0);
    let val_r = textureLoad(spectrum_texture, vec2u(u32(sampling_x)+1u, spectrum.texture_row), 0);

    // linear interpolation like this?
    let val = mix(val_l, val_r, fract(sampling_x));
    return val.x;
}



// directly from the exercises...
struct BSDFSamplingResult{
    outgoing_dir: vec3f,
    bsdf_weight: f32,
    sampling_pdf: f32
}


fn eval_intersection(intersection: Intersection, wavelength: f32, sampling_res: BSDFSamplingResult) -> vec2f{

    // pdf weights in general... like the pi/4 from diffuse or something? or does this cancel due to cosine sampling -.-
    // cosine pdf?

    // emission and throughput
    var result: vec2f = vec2f(0.0, 1.0);

    let material: Material = materials[intersection.material_ptr];
    if (material.kind == MAT_DIELECTRIC){
        let transmission = eval_spectrum(material.transmission, wavelength);
        result.y = transmission;
        result.y = 1.0f; // we always do so? // DEBUG the transmissions.

    } else {
        let reflectance = eval_spectrum(material.reflactance, wavelength);
        result.y = reflectance;
        // diffuse term?
        // result.y *= sampling_res.bsdf_weight;
    }
    if (material.kind == MAT_EMISSIVE){
        let emission = eval_spectrum(material.emission, wavelength);
        result.x += emission;
    }

    return result;
}


fn eval_direction(intersection: Intersection, wavelength: f32) -> BSDFSamplingResult{
    let material: Material = materials[intersection.material_ptr];
    var result = BSDFSamplingResult(vec3f(0), 0.0, 1.0);

    // maybe extract to functions so it's not this deep and we can evaluate both at the same same?
    switch material.kind{
        case MAT_DIELECTRIC: {
            //  TODO redo this whole thing...
            let outside_in: bool = dot(intersection.incoming_dir, intersection.normal) < 0.0;
            let interface_normal = select(-intersection.normal, intersection.normal, outside_in);

            var reflection_chance = eval_spectrum(material.reflactance, wavelength); // or the extinction one...

            var ior: f32 = eval_spectrum(material.ior, wavelength);
            let current_ior = select(ior, 1.0, outside_in); // outside medium is a vacuum to make it eaiser.
            let next_ior = select(1.0, ior, outside_in);
            let eta = current_ior / next_ior;

            let cos_i = abs(dot(-intersection.incoming_dir, interface_normal));
            reflection_chance = fresnel_reflectance(cos_i, current_ior,  next_ior);

            let f0 = (eta - 1.0) / (eta + 1.0);
            reflection_chance = fresnel_schlick(cos_i, f0*f0); // might be less correct but shows stronger dispersion (insde the tetrahedron)

            let refracted_ray = refract(intersection.incoming_dir, interface_normal, eta);

            if (dot(refracted_ray, refracted_ray) < 1e-6f){
                reflection_chance = 1.0; // total internal reflection
            }

            let rand = next2f().x;
            // TODO: fresnel stuff!
            if (rand < reflection_chance) { // reflection ray
                result.outgoing_dir = reflect(intersection.incoming_dir, interface_normal);
                result.sampling_pdf = reflection_chance;
                result.bsdf_weight = 1.0; // * reflection_pdf?
            } else { // refracted - transmission ray
                // TODO: total internal reflection?
                result.outgoing_dir = refracted_ray;
                result.sampling_pdf = 1.0 - reflection_chance;
                result.bsdf_weight = 1.0; // * refraction_pdf?
            }

            // result.outgoing_dir = interface_normal; // why does this sorta work???

        }
        // these are all the same I think so we can skip it!
        // case MAT_DIFFUSE: {
        //     return intersection.normal;
        // }
        // case MAT_DIFFUSE: {
        //     return intersection.normal;
        // }
        default: {
            // TODO: cosine weighted sampling...abs
            let local_dir: vec3f = sample_cosine();
            let local_frame: mat3x3f = get_local_frame(intersection.normal);

            result.outgoing_dir = local_frame * local_dir;
            result.bsdf_weight = 1.0; // this is the reflectance we will evaluate later?
            result.sampling_pdf = local_dir.z / PI;
            // result.outgoing_dir = sample_hemisphere(intersection.normal);
        }
    }


    return result;
}

// sorta written form the slides, seems to work but the effect is less than the approximation, this isn't isn't really used.
// TODO: implement a more correct version (maybe find a reference for it?)
fn fresnel_reflectance(cos_i: f32, n1: f32, n2: f32) -> f32 {
    // let cos_i = clamp(cos_i, 0.0, 1.0);
    let eta = n1 / n2;

    let sin_t2 = eta * eta * (1.0 - cos_i * cos_i);
    if (sin_t2 > 1.0) {
        return 1.0; // total internal reflection
    }

    let cos_t = sqrt(max(0.0, 1.0 - sin_t2));

    let rs = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t);
    let rp = (n2 * cos_i - n1 * cos_t) / (n2 * cos_i + n1 * cos_t);

    return 0.5 * (rs * rs + rp * rp);
}

fn fresnel_schlick(cos_i: f32, f0: f32) -> f32 {
    return f0 + (1.0 - f0) * pow(1.0 - cos_i, 5.0);
}


fn get_ray_radiance(in_ray: Ray, num_bounces: u32) -> f32{
    var radiance: f32 = 0.0;
    var throughput: f32 = 1.0;

    var ray= in_ray; // should be a pointer we can mutate or something?
    for (var i = 0u; i<num_bounces; i++){
        var hit: Intersection = trace_scene(ray, i>=0);
        if (!hit.valid) {break;} // we have a hole in our scene just stop here.
        var sampling_res: BSDFSamplingResult = eval_direction(hit, ray.wavelength);
        var em_tp = eval_intersection(hit, ray.wavelength, sampling_res);
        // TODO: russian roulette termination?
        radiance += throughput * em_tp.x;
        throughput *= em_tp.y;

        // update for next ray
        ray = Ray(
            hit.world_pos + 0.0001*sampling_res.outgoing_dir, // maybe we do backface culling for rays?
            sampling_res.outgoing_dir,
            ray.wavelength,
            ray.throughput * em_tp.y,
        );
    }

    return radiance;
}



struct PCG{
    state: vec2u
}

var<private> pcg: PCG; // global with state?

fn next2f() -> vec2f{
    // This is PCG2D: https://jcgt.org/published/0009/03/02/
    var s: vec2u = pcg.state;
    s = 1664525u * s + 1013904223u;
    s.x += 1664525u * s.y;
    s.y += 1664525u * s.x;
    s ^= (s >> vec2u(16u));
    s.x += 1664525u * s.y;
    s.y += 1664525u * s.x;
    s ^= (s >> vec2u(16u));

    pcg.state = s; // write back so it's updated for the next vall?
    // return bitcast<vec2f>(s); // doesn't work as expected... 
    return vec2f(s) * 2.32830643654e-10;
}

const PI = radians(180.0); // apparently: https://github.com/gpuweb/gpuweb/issues/4100
fn sample_cosine() -> vec3f{
    let rands = next2f();

    // uniform disk
    let r = sqrt(rands.x);
    let phi: f32 = 2.0f*PI*rands.y;

    let local: vec3f = vec3f(
        r * cos(phi),
        r * sin(phi),
        sqrt(max(0.0, 1.0 - rands.x)),
    );

    // TOOD: rotate towards the normal...
    
    return local;
}

// apparently not correct, so it's not used
fn sample_hemisphere(norm: vec3f) -> vec3f{
    // first the whole sphere
    let rands = next2f();

    let z = 2.0 * rands.y - 1.0;
    let phi = 2.0 * PI * rands.x;
    let sin_theta = sqrt(1.0 - z*z);

    var dir: vec3f = vec3f(
        cos(phi) * sin_theta,
        sin(phi) * sin_theta,
        z
    );

    // flip it if it's the wrong direction.
    let n_dot_dir = dot(norm, dir);

    if (n_dot_dir < 0.0) {
        // dir -= 2.0 * n_dot_dir * norm;
        // dir *= -1.0f;
        dir = -dir;
    }
    return dir;
}


// opg.hostdevice.coordinates.h::compute_local_frame maybe
// https://github.com/MomentsInGraphics/path_tracer/blob/202ee80b4046567b280767fd1fb68984146ac874/src/shaders/brdfs.glsl#L126
fn get_local_frame(in_norm: vec3f) -> mat3x3f{
    let s = select(-1.0, 1.0, in_norm.z > 0.0);
    let a = -1.0 / (s+in_norm.z);
    let b = in_norm.x * in_norm.y * a;
    let b1 = vec3f(1.0 + s * in_norm.x * in_norm.x * a, s* b, -s*in_norm.x);
    let b2 = vec3f(b, s + in_norm.y * in_norm.y * a, -in_norm.y);
    return mat3x3f(b1, b2, in_norm);
}


// copied möller trombone now: https://www.scratchapixel.com/lessons/3d-basic-rendering/ray-tracing-rendering-a-triangle//moller-trumbore-ray-triangle-intersection.html
fn ray_triangle_intersection(ray: Ray, tri: Triangle) -> Intersection {
    // look this up somewhere or make it in hardware?
    // one example could be opg.scene.componenets.shapes.mesh.cu.__closes_hit
    var res: Intersection = null_intersection();

    // barycentric basis functions (not normalized!)
    let e1: vec3f = (tri.verticies[1] - tri.verticies[0]);
    let e2: vec3f = (tri.verticies[2] - tri.verticies[0]);
    
    let pvec = cross(ray.dir, e2);
    let det = dot(e1, pvec);
    // parallel check with eps... no thanks.abs

    let inv_det = 1.0/det;
    let tvec = ray.origin - tri.verticies[0];

    let u = dot(tvec, pvec) * inv_det;
    if (u < 0.0 || u > 1.0) {return res;}

    let qvec = cross(tvec, e1);
    let v = dot(ray.dir, qvec) * inv_det;
    if (v < 0.0 || u + v > 1.0) {return res;}

    let t= dot(e2, qvec) * inv_det;
    if (t < 0.0) {return res;} // do you really need this? -> seems like it.

    res.valid = true;
    res.t = t;
    res.world_pos = ray_at(ray, t);
    res.incoming_dir = ray.dir;
    res.normal = normalize(cross(e1, e2));

    return res;
}

fn ray_sphere_intersection(ray: Ray, sph: Sphere) -> Intersection {

    var res: Intersection = null_intersection();
    // from opg.scene.components.shapes.sphere.__intersection__sphere
    // or my own working out from a while ago: https://www.shadertoy.com/view/X3KyRd
    let local: vec3f = ray.origin - sph.center;
    let a: f32 = dot(ray.dir, ray.dir);
    let b: f32 = 2.0 * dot(ray.dir, local);
    let c: f32 = dot(local, local) - (sph.radius * sph.radius);

    let discriminant: f32 = (b*b) - 4.0*a*c;
    if (discriminant < 0.0) {
        return res; // no intersection at all
    }

    let t0: f32 = (-b + sqrt(discriminant)) / (2.0*a);
    let t1: f32 = (-b - sqrt(discriminant)) / (2.0*a);

    let entry_t: f32 = min(t0, t1);
    let exit_t: f32 = max(t0, t1);

    if ((entry_t < 0.0) && (exit_t < 0.0)) {
        return res; // both intersections are behind the ray origin means we missed it.
    }

    res.valid = true;
    res.incoming_dir = ray.dir; // why would we do this here? isn't this know already?
    if ((entry_t < 0.0) && (exit_t > 0.0)) {
        res.t = exit_t; // the ray origin is inside the sphere, so we take the exit point
    } else {
        res.t = entry_t; // the ray origin is outside the sphere, so we take the entry point
    }

    res.world_pos = ray_at(ray, res.t);
    res.normal = normalize(res.world_pos - sph.center);

    return res;
}

// fn ray_aabb_intersection(ray: Ray, aabb: AABB) -> Intersection {
//     // basically the three planes as I did a while ago: 
//     var res: Intersection = null_intersection();
//     // TODO:
//     return res;
// }

// uv in clip space -1..1 (maybe with jitter one day) so not actually solving fov problems on aspect ratios
// adapted from https://www.shadertoy.com/view/M3VBWt
// TODO: can likely be one matrix?
// look_dir is uniform and normalized
// maybe if we end up with a "projection" matrix... we could also do this: https://momentsingraphics.de/CameraRays.html
// but if the logic is on the CPU it's xyz for position and az/alt for direction.. so just 5 values
fn make_camera_dir(uv: vec2f, look_dir: vec3f, h_fov: f32) -> vec3f {
    const world_up_vector: vec3f = vec3f(0,0,1);
    let look_u = normalize(cross(look_dir, world_up_vector));
    let look_v = normalize(cross(look_dir, look_u));

    let focal_length = 1.0/tan(radians(h_fov*0.5));
    let null_point = focal_length*normalize(look_dir);

    let view_dir: vec3f = (look_dir * focal_length) + ((look_u * uv.x) + (look_v * uv.y));
    return normalize(view_dir);
}

fn sample_wavelength() -> vec2f{
    // uniform case...
    const bandwidth: f32 = BAND_HIGH - BAND_LOW; // ~421

    const func = Spectrum(12u);
    const pdf = Spectrum(13u);
    const inv_cdf = Spectrum(14u);

    let rand = next2f().x;
    let uniform_x = (rand*bandwidth) + BAND_LOW; // technically should be 0..1 but all our textures index like this
    
    let sampled_wavelength = eval_spectrum(inv_cdf, uniform_x);
    var weight = eval_spectrum(pdf, sampled_wavelength);

    weight = 1.0/weight; // we divide by this weight...
    weight *= bandwidth; // because our x axis is domain?

    return vec2f(sampled_wavelength, weight);
}

// override constants to get the workgroup size in two dimensions ? that is done by the compute_texture example which could get motivation from.
@group(0) @binding(0)
var accum_tex: texture_storage_2d<rgba32float, read_write>;

@group(0) @binding(1)
var<storage, read> scene_tris: array<Triangle>;

@group(0) @binding(2)
var spectrum_texture: texture_2d<f32>;

@group(0) @binding(3)
var spectrum_sampler: sampler;

@group(0) @binding(4)
var<storage, read> materials: array<Material>;

@group(0) @binding(5)
var<storage, read> scene_shapes: array<Shape>;

@group(0) @binding(6)
var disp_tex: texture_storage_2d<rgba8unorm, write>;

var<immediate> mouse_x: f32;

// lets just make a very simple entry function which is compute but use it like a pixel shader for now.
@compute
@workgroup_size(16,16,1)
fn main(
    @builtin(global_invocation_id)  global_id: vec3<u32>,
    @builtin(local_invocation_id)   local_id: vec3<u32>,
    @builtin(workgroup_id)          wg_id: vec3<u32>,
) {
    let target_res: vec2<u32> = textureDimensions(accum_tex);
    let pixel_coord: vec2<u32> = global_id.xy;
    let accumulated = textureLoad(accum_tex, pixel_coord);
    let sample_index: u32 = u32(accumulated.a) +1;

    pcg.state = pixel_coord + vec2u(sample_index<<8); //the pixel coordinates are only 0..512

    // 0..1 right now, but should be differnt later.
    var uv = vec2f(pixel_coord) / vec2f(target_res); // * 2; -1
    uv *= 2.0;
    uv -= 1.0;
    // -1..1 no aspect ratio?
    // carefully this isn't really the center of a pixel like frag coord would be.

    let mouse_azimuth = (mouse_x / f32(target_res.x)) * 2.0 * PI;
    let camera_pos = vec3f(-sin(mouse_azimuth), -cos(mouse_azimuth), 0.0) * 1.75;
    let view_dir = normalize(-camera_pos); // look at the origin for now.


    // perspective camera thing looking "forwards"
    let wavelength_sample_res = sample_wavelength();
    let wavelength = wavelength_sample_res.x;
    let wavelength_weight = wavelength_sample_res.y;
    var r: Ray = Ray(
        camera_pos,
        make_camera_dir(uv + next2f() / vec2f(target_res), view_dir, 90.0), // pixel jitter...
        wavelength,
        wavelength_weight,
    );

    let radiance = get_ray_radiance(r, 16u);
    var xyz: vec3f= wavelenght_to_xyz(radiance, r.wavelength);

    let weight = 1.0 / f32(sample_index);
    let prev_xyz = accumulated.rgb;
    
    let combined = prev_xyz * (1.0 - weight) + xyz * weight;

    textureStore(accum_tex, pixel_coord, vec4(combined, f32(sample_index)));

    
    // TODO: will need to do read and write if we do progressive.
    
    //DEBUG scene normals like this:
    // var debug_frame = get_local_frame(trace_scene(r).normal);
    // output = (debug_frame[1]+1.0)*0.5;
    // var output = (trace_scene(r, true).normal+1.0)*0.5;
    
    // let col: vec4f = vec4f(output, 1.0);
    // textureStore(accum_tex, pixel_coord, col);
}

// seems to work!
fn wavelenght_to_xyz(intensity: f32, wavelength: f32) -> vec3f{
    const cmf_x: Spectrum = Spectrum(6u);
    const cmf_y: Spectrum = Spectrum(7u);
    const cmf_z: Spectrum = Spectrum(8u);

    let xyz_weights: vec3f = vec3f(
        eval_spectrum(cmf_x, wavelength),
        eval_spectrum(cmf_y, wavelength),
        eval_spectrum(cmf_z, wavelength)
    ); // doesn't include the actual intensities!

    return xyz_weights * intensity;

};

// maybe this is it's own entry point that
fn xyz_to_srgb(xyz: vec3f) -> vec3f{
    // transposed compared to python!
    const xyz_to_srgb: mat3x3f = mat3x3f(
        vec3f(3.24096994, -0.96924364, 0.05563008),
        vec3f(-1.53738318, 1.8759675, -0.20397696),
        vec3f(-0.49861076, 0.04155506, 1.05697151)
    );

    // no non linearity? correction E()?
    var out: vec3f =  max(xyz_to_srgb * xyz, vec3f(0));
    return out;
}

// just read out the accumulation as sRGB? (we could have different matrices for differnt color spaces, or even have them handed in via immediates?)
@compute
@workgroup_size(16, 16)
fn readout(
    @builtin(global_invocation_id)  global_id: vec3<u32>,
    @builtin(local_invocation_id)   local_id: vec3<u32>,
    @builtin(workgroup_id)          wg_id: vec3<u32>,
) {
    let target_res: vec2<u32> = textureDimensions(accum_tex);
    let pixel_coord: vec2<u32> = global_id.xy;

    let accumulated = textureLoad(accum_tex, pixel_coord);

    var rgb = xyz_to_srgb(accumulated.xyz);

    // TODO: Gamut clipping?
    // rgb = clamp(rgb, vec3f(0.0), vec3f(1.0));

    textureStore(disp_tex, pixel_coord, vec4f(rgb, 1.0));
}