export const upstream = 'https://github.com/NVIDIA/barney'
export const sdkVersion = '0.17.1'
export const source = path => `${upstream}/blob/main/${path}`
export const anariSpec = 'https://registry.khronos.org/ANARI/specs/1.0/ANARI-1.0.html'
export const haystackUpstream = 'https://github.com/ingowald/hayStack'
export const haystackReadme = `${haystackUpstream}/blob/main/README.md`
export const haystackPath = '/tutorials/multi-gpu'
export const haystackModes = {
  'multi-gpu': 'Single node · Multi-GPU',
  'single-device': 'Single device',
  mpi: 'MPI',
}

export const pages = {
  '/': { title: 'Overview', group: 'Documentation', keywords: 'intro what is Barney open source renderer scientific visualization' },
  '/quickstart': { title: 'Quickstart', group: 'Documentation', keywords: 'start setup prerequisites compiler cmake cuda OptiX CPU Linux ANARI first device' },
  '/installation': { title: 'Installation', group: 'Documentation', keywords: 'build clone install CMake Ubuntu dependencies ANARI SDK OptiX CUDA Linux CPU Embree' },
  '/docs': { title: 'Technical documentation', group: 'Documentation', keywords: 'guides integration API architecture ANARI technical manual' },
  '/docs/backends': { title: 'Backends and devices', group: 'Documentation', keywords: 'OptiX CUDA HIP HIPRT CPU Embree CMake MPI device selection subtypes extensions runtime loader device probe' },
  '/docs/geometry': { title: 'Geometry and materials', group: 'Documentation', keywords: 'triangle mesh sphere isosurface cylinder cone curve quad normals UV textures samplers image2D instance PBR physicallyBased matte attribute0' },
  '/docs/volumes': { title: 'Volumes and transfer functions', group: 'Documentation', keywords: 'structuredRegular regular grid NanoVDB Float Fp4 Fp8 Fp16 FpN unstructured AMR unitDistance valueRange roi scalar density opacity' },
  '/docs/frames': { title: 'Frames and accumulation', group: 'Documentation', keywords: 'render framebuffer color depth normal motion primitiveId objectId instanceId denoise upscale sampleLimit pixelSamples' },
  '/docs/parallel': { title: 'Parallel rendering', group: 'Documentation', keywords: 'MPI distributed multi-GPU replication data parallel partition device memory tether dataGroupID CUDA-aware hayStack' },
  '/tutorials/first-frame': { title: 'Render your first frame', group: 'Tutorials', keywords: 'triangle C++ camera material frame PPM tutorial render example' },
  [haystackPath]: { title: 'Multi-GPU rendering with hayStack', group: 'Tutorials', keywords: 'integration application offline interactive viewer hsOffline hsViewer PNG renderer ANARI_LIBRARY MPI multiple GPUs distributed data parallel replicated cluster nodes' },
  '/examples': { title: 'Example gallery', group: 'Examples', keywords: 'gallery renders geometry triangle mesh structured volumes cones transfer function' },
  '/reference/anari': { title: 'ANARI device', group: 'Reference', keywords: 'ANARI C API library device extensions frame spatial fields NanoVDB reference' },
  '/reference/native': { title: 'Native API', group: 'Reference', keywords: 'native SDK header C interface bnContextCreate CMake barney.h' },
}

export const sections = {
  '/': [['what-is-barney', 'What is Barney?'], ['get-started', 'Get started'], ['quickstart', 'Quickstart'], ['featured-examples', 'Featured examples']],
  '/quickstart': [['requirements', 'Requirements'], ['build', 'Build Barney'], ['load-device', 'Load the device']],
  '/installation': [['requirements', 'Requirements'], ['install-sdk', 'Install the ANARI SDK'], ['build-barney', 'Build Barney'], ['troubleshooting', 'Troubleshooting']],
  '/docs': [['guides', 'Technical guides'], ['object-model', 'ANARI object model']],
  '/docs/backends': [['build-options', 'Build options'], ['library-selection', 'Library and device selection'], ['device-probe', 'Inspect your installation']],
  '/docs/geometry': [['scene-graph', 'Assemble a scene'], ['triangle-meshes', 'Triangle meshes'], ['materials', 'Materials and samplers'], ['debugging', 'Debug missing surfaces']],
  '/docs/volumes': [['fields', 'Spatial fields'], ['transfer-function', 'Transfer function'], ['nano-vdb', 'NanoVDB grids'], ['example', 'Render a structured volume']],
  '/docs/frames': [['channels', 'Framebuffer channels'], ['render-loop', 'Progressive render loop'], ['renderer-parameters', 'Renderer settings'], ['debugging', 'Debug a frame']],
  '/docs/parallel': [['strategies', 'Replication vs. partitioning'], ['single-node', 'One process, multiple GPUs'], ['mpi', 'Distributed rendering with MPI'], ['diagnostics', 'Verify a parallel run']],
  '/tutorials/first-frame': [['scene', 'Create the scene'], ['run', 'Build and run']],
  [haystackPath]: [['build', 'Build hayStack'], ['run', 'Choose a rendering mode'], ['verify', 'Verify the render'], ['viewer', 'Open the interactive viewer']],
  '/examples': [['gallery', 'Gallery']],
  '/reference/anari': [['devices', 'Device subtypes'], ['parameters', 'Barney parameters'], ['extensions', 'Extensions']],
  '/reference/native': [['headers', 'Headers and usage'], ['upstream', 'Upstream reference']],
}

export const searchEntries = [
  ...Object.entries(pages).map(([path, page]) => ({ path, ...page })),
  ...Object.entries(sections).filter(([path]) => path !== '/').flatMap(([path, links]) =>
    links.map(([id, title]) => ({ path, id, title, group: pages[path].title }))),
  ...Object.entries(haystackModes).map(([mode, title]) => ({ path: haystackPath, id: 'run', mode, title: `${title} rendering`, group: 'hayStack' })),
]

export function searchDocs(query) {
  const terms = query.toLowerCase().trim().split(/\s+/).filter(Boolean)
  if (!terms.length) return searchEntries.slice(0, 5)
  return searchEntries.map(entry => {
    const title = entry.title.toLowerCase()
    const text = `${title} ${entry.group} ${entry.keywords || ''}`.toLowerCase()
    const rank = terms.every(term => text.includes(term)) ? terms.reduce((score, term) => score + (title.startsWith(term) ? 4 : title.includes(term) ? 3 : 1), 0) : 0
    return { entry, rank }
  }).filter(result => result.rank).sort((a, b) => b.rank - a.rank).slice(0, 8).map(result => result.entry)
}

export function href(path = '/', id, mode) {
  const params = new URLSearchParams()
  if (id) params.set('section', id)
  if (mode) params.set('mode', mode)
  return `#${path}${params.size ? `?${params}` : ''}`
}

export function readRoute(hash) {
  const [path, query] = hash.slice(1).split('?')
  const params = new URLSearchParams(query)
  const section = params.get('section')
  if (path === '/tutorials/haystack') {
    const legacySections = { build: 'build', offline: 'run', viewer: 'viewer' }
    return { path: haystackPath, section: Object.hasOwn(legacySections, section) ? legacySections[section] : null, mode: 'single-device' }
  }
  if (path === haystackPath) {
    const mode = params.get('mode')
    if (section === 'mpi') return { path, section: 'run', mode: 'mpi' }
    if (section === 'single-node' || section === 'distributing-data') return { path, section: 'run', mode: 'multi-gpu' }
    return { path, section, mode: Object.hasOwn(haystackModes, mode) ? mode : 'multi-gpu' }
  }
  return { path: Object.hasOwn(pages, path) ? path : '/', section, mode: null }
}

export const clone = `git clone --recurse-submodules ${upstream}.git`

export const sdk = `export PREFIX="$HOME/.local/barney"
git clone --branch v${sdkVersion} --depth 1 \\
  https://github.com/KhronosGroup/ANARI-SDK.git
cmake -S ANARI-SDK -B sdk-build \\
  -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_BUILD_TYPE=Release \\
  -DBUILD_HELIDE_DEVICE=OFF -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF
cmake --build sdk-build --config Release --parallel
cmake --install sdk-build --config Release`

export const recipes = {
  'CUDA / OptiX': { key: 'optix', flags: '-DBARNEY_BACKEND_OPTIX=ON', note: 'Requires CUDA 12 or newer and a compatible NVIDIA GPU and driver. Barney includes OWL and the OptiX headers as submodules.' },
  'CPU / Embree': { key: 'cpu', flags: '-DBARNEY_BACKEND_CPU=ON -DBARNEY_BACKEND_OPTIX=OFF', note: 'Uses Embree on the CPU. CUDA, OptiX, and an NVIDIA GPU are not required.' },
  'MPI': { key: 'mpi', flags: '-DBARNEY_BACKEND_OPTIX=ON -DBARNEY_MPI=ON', note: 'This recipe uses OptiX with MPI. Install MPI before configuring; a CUDA-aware MPI is required at runtime for this GPU configuration.' },
}

export function buildRecipe(backend, includeClone = false) {
  const { key, flags } = recipes[backend]
  const build = `barney-${key}-build`
  return `${includeClone ? `${clone}\n\n` : ''}cmake -S barney -B ${build} \\
  -DCMAKE_PREFIX_PATH="$PREFIX" -DCMAKE_INSTALL_PREFIX="$PREFIX" \\
  -DCMAKE_BUILD_TYPE=Release ${flags}
cmake --build ${build} --config Release --parallel
cmake --install ${build} --config Release`
}

export const loadDevice = `ANARILibrary library = anariLoadLibrary("barney", nullptr, nullptr);
if (!library) return 1;

ANARIDevice device = anariNewDevice(library, "default");
if (!device) {
  anariUnloadLibrary(library);
  return 1;
}
anariCommitParameters(device, device);

// Create a scene and render here.
anariRelease(device, device);
anariUnloadLibrary(library);`

export const frameCmake = `cmake_minimum_required(VERSION 3.24)
project(barney_first_frame LANGUAGES CXX)
find_package(anari ${sdkVersion} REQUIRED CONFIG)
add_executable(first-frame first-frame.cpp)
target_compile_features(first-frame PRIVATE cxx_std_17)
target_link_libraries(first-frame PRIVATE anari::anari)`

export const runFrame = `export PREFIX="$HOME/.local/barney"
cmake -S . -B build -DCMAKE_PREFIX_PATH="$PREFIX" -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
LD_LIBRARY_PATH="$PREFIX/lib:$PREFIX/lib64\${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \\
  ./build/first-frame`

export const buildHaystack = `export PREFIX="\${PREFIX:-$HOME/.local/barney}"
git clone --recurse-submodules ${haystackUpstream}.git

cmake -S hayStack -B haystack-offline \\
  -DCMAKE_PREFIX_PATH="$PREFIX" -DCMAKE_BUILD_TYPE=Release \\
  -DHS_VIEWER=OFF -DHS_CLIENT_SERVER=OFF -DHS_DISABLE_VTK=ON
cmake --build haystack-offline --target hsOffline --parallel`

const haystackScene = `'materialsTest://100@grid' \\
  --camera 6 6 16 4.5 4.5 0 0 1 0 -fovy 40 \\
  --ambient 0.6 --bg-color 0.025 0.03 0.025 1`

export const haystackLibraryPath = `export LD_LIBRARY_PATH="$PREFIX/lib:$PREFIX/lib64\${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ANARI_LIBRARY=barney`

export const runHaystack = `./haystack-offline/hsOffline ${haystackScene} \\
  -os 480 320 -spp 8 -o materials.png`

export const runHaystackMultiGpu = `HS_CUDA_DEVICES=0,1 ./haystack-offline/hsOffline -dp -ndg 2 \\
  ${haystackScene} \\
  -os 480 320 -spp 8 -o materials-multi-gpu.png`

export const buildHaystackMpi = `cmake -S hayStack -B haystack-mpi \\
  -DCMAKE_PREFIX_PATH="$PREFIX" -DCMAKE_BUILD_TYPE=Release \\
  -DHS_MPI=ON -DHS_VIEWER=OFF -DHS_CLIENT_SERVER=OFF -DHS_DISABLE_VTK=ON
cmake --build haystack-mpi --target hsOffline --parallel`

export const runHaystackMpi = `mpirun -n 2 ./haystack-mpi/hsOffline -dp -ndg 2 \\
  ${haystackScene} \\
  -os 480 320 -spp 8 -o materials-mpi.png`

export const viewHaystack = `cmake -S hayStack -B haystack-viewer \\
  -DCMAKE_PREFIX_PATH="$PREFIX" -DCMAKE_BUILD_TYPE=Release \\
  -DHS_VIEWER=ON -DHS_CLIENT_SERVER=OFF -DHS_DISABLE_VTK=ON
cmake --build haystack-viewer --target hsViewer --parallel
HS_CUDA_DEVICES=0,1 ./haystack-viewer/hsViewer -dp -ndg 2 \\
  ${haystackScene}`

export const examples = [
  {
    title: 'Triangle meshes', category: 'Geometry', tag: 'SURFACE RENDERING', image: 'sample-testorb.jpg', alt: 'Barney rendering of the TSDViewer TestORB scene',
    description: 'Triangle geometry with instancing, materials, and HDRI environment lighting.', position: 'center 52%',
  },
  {
    title: 'Procedural primitives', category: 'Geometry', tag: 'SCIENTIFIC GEOMETRY', image: 'sample-cones.jpg', alt: 'Conical geometry of varying sizes and colors rendered by Barney',
    description: 'Cones, cylinders, curves, and other geometry for scientific visualization.', position: 'center 52%',
  },
  {
    title: 'Structured volumes', category: 'Volumes', tag: 'VOLUME RENDERING', image: 'sample-chest.png', alt: 'Volumetric rendering of a chest scan with a colored transfer function',
    description: 'Explore scalar data with a transfer function that maps values to color and opacity.', position: 'center 46%',
  },
]
