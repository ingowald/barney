import { ArrowRight, ChevronRight, Code2, Cpu, Download, Layers3, Network, ScanLine, Shapes } from 'lucide-react'
import { CodeBlock } from './components.jsx'
import { Callout, DocSection, Lead, NextLink } from './pages.jsx'
import { anariSpec, frameCmake, haystackPath, href, pages, runFrame, source } from './content.js'
import volumeCode from './structured-volume.cpp?raw'
import volumeDownload from './structured-volume.cpp?url'
import probeCode from './device-info.cpp?raw'
import probeDownload from './device-info.cpp?url'

const guides = [
  ['/docs/backends', Cpu, 'Choose a backend, select a device subtype, and inspect what the installed library exposes.'],
  ['/docs/geometry', Shapes, 'Build an ANARI scene from indexed geometry, materials, samplers, and instances.'],
  ['/docs/volumes', Layers3, 'Upload scalar fields, set transfer functions, and render a generated volume.'],
  ['/docs/frames', ScanLine, 'Configure outputs, accumulate samples, and map frame channels.'],
  ['/docs/parallel', Network, 'Choose between scene replication and partitioning on one host or across MPI ranks.'],
]

function Definitions({ entries }) {
  return <dl className="definition-list technical-definitions">{entries.map(([term, description]) =>
    <div className="definition-pair" key={term}><dt><code>{term}</code></dt><dd>{description}</dd></div>
  )}</dl>
}

function Upstream({ path, children }) {
  return <a href={source(path)}>{children}</a>
}

function DocLink({ to, section, mode, children }) {
  return <a href={href(to, section, mode)}>{children}</a>
}

function ExampleSource({ name, code, url }) {
  return <>
    <p><a href={url} download={`${name}.cpp`} className="text-link"><Download size={16} /> Download {name}.cpp</a></p>
    <details className="source-details"><summary><Code2 size={17} /> View {name}.cpp <ChevronRight size={16} /></summary><CodeBlock code={code.trimEnd()} label={`${name}.cpp`} lineNumbers /></details>
  </>
}

function BuildExample({ name }) {
  const cmd = runFrame.replaceAll('first-frame', name)
  return <>
    <p>Save this as <code>CMakeLists.txt</code> beside the downloaded source:</p>
    <CodeBlock code={frameCmake.replaceAll('first-frame', name).replace('barney_first_frame', 'barney_example')} label="CMakeLists.txt" />
    <p>Build against the same prefix you used for the <DocLink to="/installation">ANARI SDK and Barney</DocLink>. On macOS, replace the Linux <code>LD_LIBRARY_PATH</code> assignment with <code>DYLD_LIBRARY_PATH="$PREFIX/lib"</code>.</p>
    <CodeBlock label="Build and run on Linux" code={cmd} />
  </>
}

export function TechnicalDocs() {
  return <>
    <Lead path="/docs">Use Barney in an ANARI application: choose a device, describe your scene, render an image, and distribute the work when a single GPU isn’t enough.</Lead>
    <DocSection id="guides" title="Technical guides">
      <div className="tech-guide-grid">{guides.map(([path, Icon, description]) =>
        <a className="path-card" href={href(path)} key={path}>
          <div className="card-top"><span className="card-icon"><Icon size={19} /></span><ArrowRight className="card-arrow" size={17} /></div>
          <h3>{pages[path].title}</h3><p>{description}</p>
        </a>
      )}</div>
    </DocSection>
    <DocSection id="object-model" title="ANARI object model">
      <ol>
        <li>Load the library and create a <DocLink to="/docs/backends">device</DocLink>. Create all objects that belong to that scene on the same device.</li>
        <li>Commit geometry and material to a <code>surface</code>, or a spatial field and transfer function to a <code>volume</code>. Use a <code>group</code> and an <code>instance</code> when you need to place or reuse a collection of objects.</li>
        <li>Commit the <code>world</code>, camera, and renderer, then bind them to a <DocLink to="/docs/frames">frame</DocLink>. Render, wait, and map the channels you requested.</li>
      </ol>
      <p>After changing an object parameter, commit the object. For mapped array edits, unmap the array so the device sees the update. Keep application-owned memory valid until ANARI is done using it. See the <a href={anariSpec}>ANARI specification</a> for the portable ownership rules.</p>
      <p>For a complete walkthrough start with <DocLink to="/tutorials/first-frame">your first frame</DocLink>. Projects using <code>bn*</code> functions directly should use the separate <DocLink to="/reference/native">native API reference</DocLink>.</p>
    </DocSection>
  </>
}

export function Backends() {
  return <>
    <Lead path="/docs/backends">The backend selects the ray-tracing implementation. The ANARI device subtype selects how Barney runs on top of that backend. A device subtype is not a GPU driver or a CMake option.</Lead>
    <DocSection id="build-options" title="Build options">
      <Definitions entries={[
        ['BARNEY_BACKEND_OPTIX', 'Enabled by default. Uses OptiX on a compatible NVIDIA GPU with a supported driver and CUDA toolchain.'],
        ['BARNEY_BACKEND_CPU', 'Builds the Embree backend. Turn off OptiX for a CPU-only build that does not need the CUDA toolchain.'],
        ['BARNEY_BACKEND_CUDA', 'Builds the native CUDA backend. It is separate from OptiX.'],
        ['BARNEY_BACKEND_HIP / HIPRT', <>Separate AMD-side build options: <code>BARNEY_BACKEND_HIP</code> and <code>BARNEY_BACKEND_HIPRT</code>. The current build does not allow mixing HIP or HIPRT with CUDA or OptiX in one configuration.</>],
        ['BARNEY_MPI', 'Off by default. Adds MPI support to the build; does not select a ray-tracing backend.'],
      ]} />
      <p>Use separate build directories. Check CMake’s output: missing toolchains or MPI can disable a requested option. See the <Upstream path="CMakeLists.txt">top-level CMake configuration</Upstream>, <Upstream path=".github/workflows/Ubuntu.yml">upstream Linux build matrix</Upstream>, and the <DocLink to="/installation" section="build-barney">installation recipes</DocLink>.</p>
    </DocSection>
    <DocSection id="library-selection" title="Library and device selection">
      <p><code>anariLoadLibrary("barney", ...)</code> uses the generic loader. Its current entry point tries compiled-in OptiX, native CUDA, HIP, and CPU backends in that order, returning the first library it can create. <code>ANARI_LIBRARY=barney</code> is useful for apps that read the ANARI environment selector; it does not override a library name hard-coded by your app.</p>
      <Definitions entries={[
        ['default', 'A regular Barney device. Start here for a local render.'],
        ['autoReplicate', 'A device subtype that manages replicated rendering. Seeing the name in a subtype list does not tell you how many GPUs the backend can actually use.'],
        ['mpi', 'Exposed by MPI-enabled builds. Create it only in an MPI-capable application; see the parallel rendering guide for setup.'],
      ]} />
      <p>Query your installed library instead of assuming all backends or subtypes are available. See <Upstream path="barney/anari/MultiDeviceLibrary.cpp">generic loader selection</Upstream> and <Upstream path="barney/anari/SingleDeviceLibrary.cpp">device subtype dispatch</Upstream>.</p>
    </DocSection>
    <DocSection id="device-probe" title="Inspect your installation">
      <p>The probe prints the installed library’s device subtypes, the extensions on <code>default</code>, and its volume and field subtypes. Use it to distinguish a loader failure from a missing subtype. It does not exercise a render or report all optional behavior on the host.</p>
      <ExampleSource name="device-info" code={probeCode} url={probeDownload} />
      <BuildExample name="device-info" />
      <p>If loading fails, check the shared-library search path and that the SDK and Barney were installed to the expected prefix. If the device loads but a requested feature fails, check the status callback and the relevant backend requirements.</p>
    </DocSection>
    <NextLink to="/docs/geometry">Geometry and materials</NextLink>
  </>
}

export function Geometry() {
  return <>
    <Lead path="/docs/geometry">Supply geometry and shading separately, then attach both to a surface. Barney builds scene acceleration structures from those committed objects.</Lead>
    <DocSection id="scene-graph" title="Assemble a scene">
      <p>For a simple scene, pass arrays of surfaces, volumes, or lights directly to the world. Barney wraps these objects in an implicit group and instance. To reuse geometry with different transforms, put surfaces in a group and create a <code>transform</code> instance for each placement. Set the world’s <code>instance</code> parameter to the instance array.</p>
      <p>The built-in geometry factory handles <code>triangle</code>, <code>quad</code>, <code>sphere</code>, <code>cylinder</code>, <code>cone</code>, <code>curve</code>, and <code>isosurface</code>. An isosurface extracts a level of a spatial field using <code>field</code> and a scalar <code>isovalue</code> or an array <code>isovalues</code>; a volume uses the same kind of field but integrates opacity and color along the ray.</p>
      <p>See <Upstream path="barney/anari/World.cpp">world assembly</Upstream> and <Upstream path="barney/anari/Geometry.cpp">geometry dispatch</Upstream> for implementation details.</p>
    </DocSection>
    <DocSection id="triangle-meshes" title="Triangle meshes">
      <Definitions entries={[
        ['vertex.position', <>1D array of <code>ANARI_FLOAT32_VEC3</code>, one XYZ position per vertex.</>],
        ['primitive.index', <>Optional 1D array of <code>ANARI_UINT32_VEC3</code>, one zero-based vertex triplet per triangle. Without indices, supply three consecutive vertices for each triangle.</>],
        ['vertex.normal', 'Optional vertex normals for smooth shading. Keep the array aligned with the positions.'],
        ['vertex.attribute0', 'Optional vertex attribute, often used for UVs. Store UVs as float2 values and choose this attribute on the sampler.'],
        ['faceVarying.attribute0', 'UVs per triangle corner. Use these at seams where a shared position needs different coordinates on adjacent faces. Barney also reads face-varying normals and tangents.'],
      ]} />
      <CodeBlock label="Bind a geometry and material to a surface" code={`ANARISurface surface = anariNewSurface(device);
anariSetParameter(device, surface, "geometry", ANARI_GEOMETRY, &mesh);
anariSetParameter(device, surface, "material", ANARI_MATERIAL, &material);
anariCommitParameters(device, surface);`} />
      <p>The <DocLink to="/tutorials/first-frame">first-frame example</DocLink> includes a complete triangle, material, light, and camera setup.</p>
    </DocSection>
    <DocSection id="materials" title="Materials and samplers">
      <p>Use <code>matte</code> with <code>color</code> for a diffuse surface, or <code>physicallyBased</code> with <code>baseColor</code>, <code>metallic</code>, and <code>roughness</code>. For color inputs, Barney accepts a float3/float4 constant, a string naming a geometry attribute such as <code>color</code>, or a sampler object. A geometry attribute supplies data; it does not change the material until the material references it.</p>
      <p>For a textured base color, create an <code>image2D</code> sampler with an <code>image</code> array, set <code>inAttribute</code> to <code>attribute0</code> (its default), then bind the sampler as <code>baseColor</code>. Configure <code>filter</code> and <code>wrapMode1</code>/<code>wrapMode2</code> on the sampler. See the <Upstream path="barney/anari/Material.cpp">material parameter readers</Upstream> and <Upstream path="barney/anari/Sampler.cpp">sampler implementation</Upstream> for subtype-specific parameters.</p>
    </DocSection>
    <DocSection id="debugging" title="Debug missing surfaces">
      <ol>
        <li>Check the triangle indices against the position count and verify instances use the intended transforms.</li>
        <li>Render with a constant matte color first. If that works, inspect attribute names, array lengths, and texture coordinates before reintroducing samplers.</li>
        <li>Check camera direction, clipping, and lighting. Use <DocLink to="/docs/frames" section="channels">depth or object IDs</DocLink> to distinguish missing geometry from a shading problem.</li>
      </ol>
    </DocSection>
    <NextLink to="/docs/volumes">Volumes and transfer functions</NextLink>
  </>
}

export function Volumes() {
  return <>
    <Lead path="/docs/volumes">A spatial field defines where to sample scalar data. A volume defines how those samples affect light. You can change the transfer function without replacing the input grid.</Lead>
    <DocSection id="fields" title="Spatial fields">
      <Definitions entries={[
        ['structuredRegular', <>Regular grid in a <code>data</code> array3D. The adapter accepts <code>ANARI_FLOAT32</code>, <code>ANARI_UFIXED8</code>, and <code>ANARI_UINT8</code>. The 8-bit types use the same normalized native representation.</>],
        ['unstructured', <>Supply float3 <code>vertex.position</code>, a flat <code>index</code> connectivity array, plus <code>cell.type</code> and <code>cell.begin</code> per cell. Supply either <code>vertex.data</code> for vertex-centered scalars or <code>cell.data</code> for cell-centered scalars.</>],
        ['nanovdb', 'Sparse scalar grid provided as one serialized grid in a 1D byte array.'],
        ['blockStructured', <>For AMR, supply <code>block.origin</code> and <code>block.dimensions</code> as int3 arrays and <code>block.level</code> as an int array. Concatenate each block’s float scalars in <code>data</code>, in the same order as the block descriptors. Level <var>L</var> scales base cell spacing by 2<sup>−<var>L</var></sup>.</>],
      ]} />
      <p>For a regular grid, <code>origin</code> is the position of the first sample and <code>spacing</code> is the distance between samples on each axis; both are float3. For contiguous data, order the array with x varying fastest. To crop a field, set <code>roi</code> (<code>ANARI_FLOAT32_BOX3</code>) in field coordinates. See the <Upstream path="barney/anari/SpatialField.cpp">field adapter</Upstream> for array handling and the <Upstream path="doc/ANARI.md">upstream ANARI notes</Upstream> for ROI behavior.</p>
    </DocSection>
    <DocSection id="transfer-function" title="Transfer function">
      <p>Create a <code>transferFunction1D</code> volume, set its field as <code>value</code>, then put the volume in a world or group. Start with a simple opacity ramp that makes low values transparent.</p>
      <Definitions entries={[
        ['valueRange', <>A float box1 with the lower and upper scalar values covered by the color and opacity maps. Defaults to <code>[0, 1]</code>; use increasing bounds that match your data.</>],
        ['color', 'A nonempty 1D array of float3 RGB or float4 RGBA samples, or a constant float3/float4. Entries are spaced evenly over the value range.'],
        ['opacity', 'A nonempty 1D array of float samples, or a constant float. With RGBA entries and an opacity array, the interpolated opacity multiplies the interpolated alpha.'],
        ['unitDistance', 'A positive float in scene units, default 1. Barney applies the reciprocal as a density scale: smaller distances make the same field more opaque.'],
      ]} />
      <p>Barney resamples the color and opacity arrays to the longer array’s length. Use matching lengths if you want color and opacity knots at the same scalar values. See <Upstream path="barney/anari/Volume.cpp">volume parameter handling</Upstream> and <Upstream path="doc/Scattering.md">volume scattering</Upstream> for the separate <code>principledVolume</code> workflow.</p>
    </DocSection>
    <DocSection id="nano-vdb" title="NanoVDB grids">
      <p>Pass the contiguous memory of one compatible NanoVDB scalar grid as <code>data</code> (<code>ANARI_ARRAY1D</code> of <code>ANARI_UINT8</code>). Load or extract the grid with NanoVDB tooling first. The file bytes of a <code>.nvdb</code> container are not a substitute for the grid buffer.</p>
      <p>Barney accepts Float, Fp4, Fp8, Fp16, and FpN. Set <code>filter</code> to the exact string <code>nearest</code> or <code>linear</code>. Unset, unknown, or <code>cubic</code> values use linear filtering. Buffer checks do not constitute full topology validation; use grids produced by compatible NanoVDB tooling.</p>
      <p>For updates made through ANARI array map/unmap, the adapter rebuilds native field data and rebinds dependent volumes as needed. See the <Upstream path="tests/README.nanovdb.md">upstream NanoVDB regression notes</Upstream> for tested updates, filter comparisons, and backend coverage.</p>
    </DocSection>
    <DocSection id="example" title="Render a structured volume">
      <p>This sample generates a 48³ density grid and renders it with a four-point transfer function. No external dataset is needed. The output below was generated using Barney’s CPU/Embree backend.</p>
      <ExampleSource name="structured-volume" code={volumeCode} url={volumeDownload} />
      <BuildExample name="structured-volume" />
      <p>Open <code>structured-volume.ppm</code>. Try doubling <code>unitDistance</code> for a more transparent image, or change the opacity array to reveal lower-density voxels.</p>
      <figure className="tutorial-figure">
        <img src={`${import.meta.env.BASE_URL}barney-structured-volume.png`} alt="Barney render of a spherical density field with a teal outer shell and warm core" width="384" height="384" loading="lazy" />
        <figcaption>Barney CPU/Embree render · 384 × 384 pixels.</figcaption>
      </figure>
    </DocSection>
    <NextLink to="/docs/frames">Frames and accumulation</NextLink>
  </>
}

export function Frames() {
  return <>
    <Lead path="/docs/frames">A frame binds a world, camera, and renderer to an output size and a set of channels. Reuse the same committed frame to progressively refine an unchanged view.</Lead>
    <DocSection id="channels" title="Framebuffer channels">
      <p>Set <code>size</code> as <code>ANARI_UINT32_VEC2</code> and bind <code>world</code>, <code>camera</code>, and <code>renderer</code>. Request each output by setting its <code>channel.*</code> parameter with <code>ANARI_DATA_TYPE</code> before committing the frame.</p>
      <Definitions entries={[
        ['channel.color', <>Use <code>ANARI_UFIXED8_RGBA_SRGB</code> for display output, <code>ANARI_UFIXED8_VEC4</code> for linear 8-bit RGBA, or <code>ANARI_FLOAT32_VEC4</code> for float RGBA.</>],
        ['channel.depth', <>Request <code>ANARI_FLOAT32</code>.</>],
        ['channel.primitiveId / objectId / instanceId', <>Request <code>ANARI_UINT32</code> for each of these three ID channels. The case in each parameter name matters.</>],
        ['channel.normal', <>Request <code>ANARI_FLOAT32_VEC3</code>.</>],
        ['channel.motion', <>Barney extension; request <code>ANARI_FLOAT32_VEC2</code>.</>],
      ]} />
      <p>Request only the channels you read. For picking or inspection, use the ID channel that matches your scene structure: primitive within geometry, object, or instance. See <Upstream path="barney/anari/Frame.cpp">channel allocation and readback</Upstream>.</p>
    </DocSection>
    <DocSection id="render-loop" title="Progressive render loop">
      <p>Commit changed parameters once, call <code>anariRenderFrame</code>, then wait before reading the result. Pass <code>ANARI_NO_WAIT</code> to <code>anariFrameReady</code> if you want to check from an event loop instead of blocking there.</p>
      <CodeBlock label="Submit and read a committed frame" code={`for (int pass = 0; pass < 4; ++pass) {
  anariRenderFrame(device, frame);
  anariFrameReady(device, frame, ANARI_WAIT);
}

uint32_t width = 0, height = 0;
ANARIDataType type = ANARI_UNKNOWN;
const void *pixels =
    anariMapFrame(device, frame, "channel.color", &width, &height, &type);
if (pixels) {
  // Read or copy width × height pixels using the returned type.
  anariUnmapFrame(device, frame, "channel.color");
}`} />
      <p>Map the final pass if you only need the final image. Unmap before mapping the same channel again and don’t keep the pointer after unmap. Barney flushes pending object commits before rendering and resets accumulation when the device detects newer object finalizations. Avoid recommitting unchanged objects for every pass.</p>
    </DocSection>
    <DocSection id="renderer-parameters" title="Renderer settings">
      <Definitions entries={[
        ['pixelSamples', 'Integer, default 1. Target samples per pixel for each render submission.'],
        ['sampleLimit', 'Integer, default 1024, clamped to at least 1. Caps progressive sampling.'],
        ['background', 'Float4 background color, or an array2D for a background image.'],
        ['ambientRadiance', 'Float, default 1. Sets the ambient-light contribution.'],
        ['denoise / upscale', 'Booleans, off by default. Set them on the renderer. Denoising depends on backend support; upscaling requires a compatible RTX/OptiX build.'],
        ['volumeMultiScatter / maxVolumeBounces', 'Boolean (default false) and integer (default 8). Control multiple volume scattering and its bounce budget.'],
      ]} />
      <p>Set denoising and upscaling before committing the frame so its framebuffer is configured from the renderer. See <Upstream path="barney/anari/Renderer.cpp">renderer parameter handling</Upstream> and the <Upstream path="barney/rtcore/optix/Denoiser.cpp">OptiX denoiser implementation</Upstream>.</p>
    </DocSection>
    <DocSection id="debugging" title="Debug a frame">
      <p>If a frame is blank, check the status callback for missing or invalid world, camera, or renderer objects. Confirm that the camera can see the scene using a background that contrasts with the objects. If the image buffer looks corrupted, check the mapped width, height, and pixel type against your output code.</p>
      <p>For timing, query the frame’s <code>duration</code> property as <code>ANARI_FLOAT32</code> in seconds. Measure the complete wait, readback, and image-write path separately if you want end-to-end timing.</p>
    </DocSection>
    <NextLink to="/docs/parallel">Parallel rendering</NextLink>
  </>
}

export function Parallel() {
  return <>
    <Lead path="/docs/parallel">Decide whether to copy the whole scene to every worker or split the scene into data groups. That decision affects both what fits in GPU memory and how you verify the result.</Lead>
    <DocSection id="strategies" title="Replication vs. partitioning">
      <Definitions entries={[
        ['Replication', <>Every participating GPU holds the full scene. Use it when the scene fits on one GPU and you want to divide rendering work. In hayStack this is <code>-dr</code>; Barney also exposes an <code>autoReplicate</code> device for ANARI apps.</>],
        ['Partitioning', <>Different data groups hold different pieces of the scene. Use it when the data is partitionable and a full copy per GPU is too large. In hayStack this is <code>-dp</code>; <code>-ndg</code> sets the group count.</>],
      ]} />
      <p>A data group identifies a partition, not a physical GPU. More workers don’t guarantee a balanced split: compare the data and peak memory assigned to each group. Leave room for acceleration structures, framebuffers, and temporary storage in addition to the source arrays.</p>
    </DocSection>
    <DocSection id="single-node" title="One process, multiple GPUs">
      <p>Run the <DocLink to={haystackPath} section="run" mode="multi-gpu">hayStack two-GPU walkthrough</DocLink> first. <code>HS_CUDA_DEVICES=0,1</code> selects two CUDA ordinals visible to hayStack. Those ordinals are relative to <code>CUDA_VISIBLE_DEVICES</code> if it is set. The example maps one data group to each GPU.</p>
      <p>For a custom ANARI integration, Barney reads <code>cudaDevice</code> and <code>dataGroupID</code> along with <code>tetherIndex</code>, <code>tetherCount</code>, and <code>tetherDevice</code> at the first device commit. These are Barney-specific controls, not portable ANARI parameters. Create slot 0 first, attach its peers to that device, and commit all of them before using the shared context. At frame time, submit from slot 0 first; the render is dispatched when all tethered frames arrive. Read the resulting framebuffer from slot 0.</p>
      <p>See <Upstream path="barney/anari/Device.cpp">device initialization</Upstream> and <Upstream path="barney/anari/Frame.cpp">tethered render submission</Upstream>.</p>
    </DocSection>
    <DocSection id="mpi" title="Distributed rendering with MPI">
      <p>Build Barney with <code>BARNEY_MPI=ON</code> and hayStack with <code>HS_MPI=ON</code>. Use the same MPI implementation for both builds and your launcher. Start with one GPU per rank. GPU runs require a CUDA-aware MPI runtime because Barney transfers device memory directly.</p>
      <p>Use the <DocLink to={haystackPath} section="run" mode="mpi">hayStack MPI recipe</DocLink> to test two ranks. On a cluster, use the launcher’s per-rank GPU assignment and make the same program, libraries, and scene inputs accessible on each rank. If each rank sees one distinct physical GPU, each rank can legitimately report logical GPU <code>0</code>.</p>
    </DocSection>
    <DocSection id="diagnostics" title="Verify a parallel run">
      <ol>
        <li>Get a reference image with the <DocLink to={haystackPath} section="run" mode="single-device">single-device recipe</DocLink>. Use the same camera and render settings on multiple devices; Monte Carlo images need not be pixel-identical.</li>
        <li>Check the reported data-group count and GPU binding for each worker. If parts of the scene disappear, verify both the group assignment and whether the input exposes enough loadable pieces.</li>
        <li>For GPU MPI, look for <code>testing MPI transfer of device memory ... ok</code> where applicable. If the check fails, verify GPU binding and that the loaded MPI supports device buffers. See the <Upstream path="barney/native/MPIContext.cpp">MPI startup test</Upstream>.</li>
      </ol>
      <Callout>Start with a small scene to verify the setup. Then measure GPU memory usage and end-to-end frame time with a representative dataset before choosing a parallel strategy.</Callout>
    </DocSection>
    <NextLink to={haystackPath}>Multi-GPU rendering with hayStack</NextLink>
  </>
}
