import { useId, useState } from 'react'
import { ArrowRight, ArrowUpRight, BookOpen, ChevronRight, Code2, Download, Info, ListFilter, Monitor, Zap } from 'lucide-react'
import { BuildTabs, CodeBlock, Cta, TabStrip } from './components.jsx'
import { anariSpec, buildHaystack, buildHaystackMpi, clone, examples, frameCmake, haystackLibraryPath, haystackModes, haystackPath, haystackReadme, haystackUpstream, href, loadDevice, pages, runFrame, runHaystack, runHaystackMpi, runHaystackMultiGpu, sdk, sdkVersion, source, upstream, viewHaystack } from './content.js'
import firstFrame from './first-frame.cpp?raw'
import downloadFrame from './first-frame.cpp?url'

const cards = [
  { title: 'Quickstart', description: 'Build Barney and load your first ANARI device.', icon: Zap, to: '/quickstart' },
  { title: 'Technical documentation', description: 'Learn how Barney handles scene data, frames, and parallel rendering.', icon: BookOpen, to: '/docs' },
  { title: 'Tutorials', description: 'Follow step-by-step guides from your first frame to multi-GPU rendering.', icon: BookOpen, to: '/tutorials/first-frame' },
  { title: 'API Reference', description: 'Explore the ANARI device and Barney’s native API.', icon: Code2, to: '/reference/anari' },
]

export function Breadcrumb({ group, title, parent = '/' }) {
  return <nav className="breadcrumb" aria-label="Breadcrumb">
    {title ? <a href={href(parent)}>{group}</a> : <span>{group}</span>}
    <ChevronRight size={13} /><span aria-current="page">{title || 'Overview'}</span>
  </nav>
}

function SectionHeading({ eyebrow, title, children, trailing }) {
  return <div className="section-heading">
    <div>{eyebrow && <div className="eyebrow">{eyebrow}</div>}<h2>{title}</h2>{children && <p>{children}</p>}</div>
    {trailing}
  </div>
}

function ExampleCards({ items }) {
  return <div className="example-grid">
    {items.map(item => <a className="example-card" key={item.title} href={source(`samples/${item.image}`)}>
      <div className="example-image"><img src={`${import.meta.env.BASE_URL}${item.image}`} alt={item.alt} loading="lazy" style={{ objectPosition: item.position }} /></div>
      <div className="example-card-body"><div className="eyebrow">{item.tag}</div>
        <h3>{item.title}<ArrowUpRight size={15} /></h3><p>{item.description}</p>
      </div>
    </a>)}
  </div>
}

export function Overview() {
  return <>
    <Breadcrumb group="Documentation" />
    <section className="hero" id="what-is-barney" aria-labelledby="hero-title">
      <div className="hero-art"><img src={`${import.meta.env.BASE_URL}barney-hero.jpg`} alt="Translucent orange and blue structures in a Barney render of a simulated jet flow" fetchPriority="high" /></div>
      <div className="hero-shade" />
      <a className="hero-readout" href={source('jpg/jets.jpg')}><span /> BARNEY RENDER <i /> JET FLOW <ArrowUpRight size={12} /></a>
      <div className="hero-content">
        <div className="hero-badge"><span /> OPEN SOURCE</div>
        <h1 id="hero-title">Barney</h1>
        <p className="hero-subtitle">Scalable rendering for<br className="hero-break" /> scientific visualization.</p>
        <p className="hero-description">An open-source ANARI renderer built to scale from a single GPU to multi-node clusters.</p>
        <div className="hero-actions">
          <Cta primary to={href('/quickstart')}>Quickstart</Cta>
          <Cta to={href('/examples')}>Explore examples</Cta>
        </div>
      </div>
    </section>

    <section className="home-section" id="get-started">
      <SectionHeading eyebrow="LEARN" title="Get started">Everything you need to build, use, and extend Barney.</SectionHeading>
      <div className="path-grid">
        {cards.map(({ title, description, icon: Icon, to }) => <a className="path-card" href={href(to)} key={title}>
          <div className="card-top"><span className="card-icon"><Icon size={19} /></span><ArrowUpRight size={17} className="card-arrow" /></div>
          <h3>{title}</h3><p>{description}</p>
        </a>)}
      </div>
    </section>

    <section className="home-section" id="quickstart">
      <SectionHeading eyebrow="BUILD" title="Quickstart" trailing={<a className="text-link" href={href('/quickstart')}>Full quickstart <ArrowRight size={15} /></a>}>
        Set <code>PREFIX</code> to your ANARI SDK install directory, then select a backend.
      </SectionHeading>
      <BuildTabs preview />
    </section>

    <section className="home-section" id="featured-examples">
      <SectionHeading eyebrow="EXPLORE" title="Featured examples" trailing={<a className="text-link" href={href('/examples')}>View gallery <ArrowRight size={15} /></a>}>
        See how Barney renders surfaces, primitives, and volume data.
      </SectionHeading>
      <ExampleCards items={examples} />
    </section>
  </>
}

export function Lead({ path, children }) {
  const { title, group } = pages[path]
  const label = path.startsWith('/docs/') ? 'Technical documentation' : group
  return <><Breadcrumb group={label} title={title} parent={path.startsWith('/docs/') ? '/docs' : '/'} /><div className="doc-lead">
    <div className="eyebrow">{label.toUpperCase()}</div><h1>{title}</h1><p>{children}</p>
  </div></>
}

export function DocSection({ id, title, children }) {
  return <section className="doc-section" id={id}><h2>{title}</h2>{children}</section>
}

export function Callout({ children }) {
  return <aside className="callout"><Info size={18} /><div>{children}</div></aside>
}

export function NextLink({ to, children }) {
  return <a className="next-link" href={href(to)}><span><small>UP NEXT</small><strong>{children}</strong></span><ArrowRight size={20} /></a>
}

export function Quickstart() {
  return <>
    <Lead path="/quickstart">Build Barney from source and load it in an ANARI application. Use an NVIDIA GPU with OptiX, or select Embree for a CPU-only build.</Lead>
    <DocSection id="requirements" title="Requirements">
      <p>These commands target a Linux shell. Install Git, CMake 3.24 or later, a C++20 compiler, and ANARI SDK {sdkVersion}. If you still need the SDK, <a href={href('/installation', 'install-sdk')}>install it first</a> and keep <code>PREFIX</code> set in the same shell.</p>
    </DocSection>
    <DocSection id="build" title="Build Barney">
      <p>The commands clone Barney and its submodules, then install Barney alongside the SDK.</p>
      <BuildTabs preview />
    </DocSection>
    <DocSection id="load-device" title="Load the device">
      <p>In an ANARI application, load the <code>barney</code> library, then create a <code>default</code> device. If your application uses ANARI’s environment selector, set <code>ANARI_LIBRARY=barney</code> instead.</p>
      <CodeBlock label="C++" code={loadDevice} />
      <Callout>ANARI must be able to find the installed Barney library. On Linux, see the <a href={href('/installation', 'troubleshooting')}>library lookup notes</a> if loading fails.</Callout>
    </DocSection>
    <NextLink to="/tutorials/first-frame">Render your first frame</NextLink>
  </>
}

export function Installation() {
  return <>
    <Lead path="/installation">Install the ANARI SDK and Barney into a shared prefix. Choose the backend for your hardware and workload.</Lead>
    <DocSection id="requirements" title="Requirements">
      <ul><li><strong>All builds:</strong> Git, CMake 3.24+, a C++20 compiler, and an installed ANARI SDK {sdkVersion}.</li>
        <li><strong>OptiX:</strong> a supported NVIDIA GPU and driver, and CUDA 12+. Barney includes OWL and the OptiX headers as submodules.</li>
        <li><strong>MPI:</strong> an MPI development installation for builds; the GPU configuration needs CUDA-aware MPI at runtime.</li></ul>
    </DocSection>
    <DocSection id="install-sdk" title="Install the ANARI SDK">
      <p>Run this from a directory where you can clone both repositories. The examples were tested with SDK {sdkVersion}; older SDKs may lack APIs Barney uses. The SDK’s example applications and tests aren’t needed.</p>
      <CodeBlock code={sdk} label="Install ANARI SDK" />
    </DocSection>
    <DocSection id="build-barney" title="Build Barney">
      <CodeBlock code={clone} label="Clone Barney" />
      <p>Build and install with the same <code>PREFIX</code> used for ANARI.</p>
      <BuildTabs />
      <p>See <a href={href('/docs/backends')}>backends and devices</a> for backend selection, available build flags, and a runtime probe.</p>
    </DocSection>
    <DocSection id="troubleshooting" title="Troubleshooting">
      <p><strong>CMake can’t find ANARI:</strong> confirm that you ran <code>cmake --install sdk-build</code> and passed the same prefix in <code>CMAKE_PREFIX_PATH</code>.</p>
      <p><strong>ANARI can’t load Barney:</strong> check where the install placed the shared libraries. If that directory isn’t on your Linux loader’s search path, add it before starting the ANARI application:</p>
      <CodeBlock label="Linux library path" code={'export LD_LIBRARY_PATH="$PREFIX/lib:$PREFIX/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"'} />
      <p>See the <a href={source('README.md')}>upstream README</a> and <a href={source('.github/workflows/Ubuntu.yml')}>Linux build matrix</a> for additional configurations.</p>
    </DocSection>
    <NextLink to="/quickstart">Load a Barney device</NextLink>
  </>
}

export function FirstFrame() {
  return <>
    <Lead path="/tutorials/first-frame">Render a green triangle to an image using Barney and the ANARI C API from C++.</Lead>
    <DocSection id="scene" title="Create the scene">
      <p>Complete <a href={href('/installation')}>installation</a> first. Save the example as <code>first-frame.cpp</code>. It creates triangle geometry, a matte material, a directional light, a perspective camera, and a 512 × 512 frame.</p>
      <p><a href={downloadFrame} download="first-frame.cpp" className="text-link"><Download size={16} /> Download first-frame.cpp</a></p>
      <details className="source-details"><summary><Code2 size={17} /> View the complete example <ChevronRight size={16} /></summary><CodeBlock code={firstFrame.trimEnd()} label="first-frame.cpp" lineNumbers /></details>
    </DocSection>
    <DocSection id="run" title="Build and run">
      <p>In the same directory, save this as <code>CMakeLists.txt</code>:</p>
      <CodeBlock code={frameCmake} label="CMakeLists.txt" />
      <p>Configure against the SDK and run the program. Adjust the prefix if you installed somewhere else.</p>
      <CodeBlock code={runFrame} label="Build and run the sample" />
      <p>Open <code>first-frame.ppm</code> in an image viewer that supports PPM. The sample waits for the frame, maps the color buffer, writes its RGB channels, and releases the scene objects.</p>
      <p>Next, learn how to <a href={href('/docs/geometry')}>supply meshes and materials</a> or <a href={href('/docs/frames')}>accumulate samples and read additional channels</a>.</p>
    </DocSection>
    <NextLink to={haystackPath}>Multi-GPU rendering with hayStack</NextLink>
  </>
}

export function Haystack({ mode = 'multi-gpu' }) {
  const tabsId = useId()
  return <>
    <Lead path={haystackPath}>Use <a href={haystackUpstream}>hayStack</a> to partition a scene and Barney to render it across multiple GPUs. Start with two GPUs on one machine, verify the setup on one device, or scale out with MPI. The built-in scene needs no download.</Lead>
    <DocSection id="build" title="Build hayStack">
      <p>Install <a href={href('/installation')}>Barney and ANARI SDK {sdkVersion}</a> into the same prefix. Use Barney’s CUDA/OptiX recipe for GPU rendering, CPU/Embree for a local smoke test, or the MPI recipe for a distributed GPU run. If you installed them somewhere other than the default, set <code>PREFIX</code> first.</p>
      <CodeBlock code={buildHaystack} label="Build hayStack offline" />
      <p>This builds <code>hsOffline</code> for a single process, without a desktop window or VTK readers. The MPI tab builds a separate executable. On Linux, set Barney as the renderer and make its shared libraries discoverable before running any of the commands below:</p>
      <CodeBlock code={haystackLibraryPath} label="Select the Barney ANARI backend" />
    </DocSection>
    <DocSection id="run" title="Choose a rendering mode">
      <div className="workflow-tabs">
        <TabStrip id={tabsId} items={Object.entries(haystackModes)} label="hayStack rendering mode" selected={mode}
          onSelect={next => { window.location.hash = href(haystackPath, 'run', next) }} />
        <div className="workflow-panel" role="tabpanel" id={`${tabsId}-panel`} aria-labelledby={`${tabsId}-${mode}`} tabIndex={0}>
          {mode === 'multi-gpu' && <>
            <p>Run one hayStack process with two visible NVIDIA GPUs. <code>HS_CUDA_DEVICES=0,1</code> selects their logical CUDA ordinals. <code>-dp -ndg 2</code> splits the scene into two data groups, one per GPU in this example.</p>
            <CodeBlock code={runHaystackMultiGpu} label="Render across two GPUs" />
            <p>In <code>materialsTest://100@grid</code>, <code>100@</code> gives hayStack 100 loadable pieces to distribute. It does not request 100 GPUs. When adapting this example, choose input that can be broken into enough pieces for the requested groups.</p>
            <p>To replicate the scene across both GPUs instead, replace <code>-dp -ndg 2</code> with <code>-dr</code> and keep the same GPU list. Each GPU then needs enough memory for the full scene.</p>
          </>}
          {mode === 'single-device' && <>
            <p>Use the CPU/Embree build to check installation and scene loading without a GPU. On macOS, set <code>DYLD_LIBRARY_PATH="$PREFIX/lib"</code> as an exported variable in place of the Linux loader path. To test one GPU on Linux, use the OptiX build and prefix the command with <code>HS_CUDA_DEVICES=0</code>.</p>
            <CodeBlock code={runHaystack} label="Render on one device" />
          </>}
          {mode === 'mpi' && <>
            <p>For distributed GPU rendering, build Barney with <code>BARNEY_MPI=ON</code> and hayStack with <code>HS_MPI=ON</code>. Use the same MPI implementation for both builds and the launcher. GPU rendering needs a CUDA-aware MPI runtime.</p>
            <CodeBlock code={buildHaystackMpi} label="Build MPI-enabled hayStack" />
            <p>This Open MPI example uses two ranks and two data groups. Arrange for one GPU per rank. On a managed cluster, use the launcher’s per-rank GPU binding and make sure both the executable and its libraries are accessible to every rank. Don’t export the same <code>HS_CUDA_DEVICES</code> list to all ranks.</p>
            <CodeBlock code={runHaystackMpi} label="Render with two MPI ranks" />
            <p>On a single unmanaged host, hayStack can choose one GPU per local rank if neither <code>HS_CUDA_DEVICES</code> nor <code>CUDA_VISIBLE_DEVICES</code> is set. When specifying <code>-ndg</code> in MPI mode, the group count must divide the rank count.</p>
          </>}
        </div>
      </div>
    </DocSection>
    <DocSection id="verify" title="Verify the render">
      <p>For either two-group recipe, look for <code>content assignment: created 2 data groups</code> and device log entries for both data ranks. On one host, check that the GPU IDs are distinct. With MPI, two ranks may each report GPU <code>0</code> if their launcher exposes a different physical GPU to each rank.</p>
      <p>Open the output PNG. You should see the same material grid as the CPU reference below; this small scene is a setup check, not a performance benchmark.</p>
      <figure className="tutorial-figure">
        <img src={`${import.meta.env.BASE_URL}haystack-materials.png`} alt="A grid of red spheres showing changes in material roughness and reflectivity" width="480" height="320" loading="lazy" />
        <figcaption><code>materials.png</code> · CPU reference image, 480 × 320.</figcaption>
      </figure>
      <Callout>If hayStack can’t load Barney, check where <code>libanari_library_barney</code> was installed and add that directory to your platform’s library search path. See <a href={href('/installation', 'troubleshooting')}>installation troubleshooting</a>.</Callout>
      <p>See <a href={href('/docs/parallel')}>parallel rendering</a> for how data groups, device selection, and framebuffer ownership fit together.</p>
    </DocSection>
    <DocSection id="viewer" title="Open the interactive viewer">
      <p>Once the offline run works, build <code>hsViewer</code> on a Linux desktop with OpenGL and GLFW development packages (such as <code>libgl1-mesa-dev</code> and <code>libglfw3-dev</code> on Ubuntu). Keep the Barney environment variables from the build section.</p>
      <CodeBlock code={viewHaystack} label="Build and open the two-GPU viewer" />
      <p>Left-drag to orbit, scroll to move in or out, and press <kbd>!</kbd> to save a screenshot. For a CPU viewer session, use the CPU build of Barney and omit <code>HS_CUDA_DEVICES</code>, <code>-dp</code>, and <code>-ndg 2</code>. See the <a href={haystackReadme}>hayStack README</a> for supported inputs and controls.</p>
    </DocSection>
    <NextLink to="/reference/anari">ANARI device reference</NextLink>
  </>
}

export function Gallery() {
  const [filter, setFilter] = useState('All')
  return <>
    <Lead path="/examples">Explore original renders from Barney, or follow the hayStack guide to produce an image with the renderer yourself.</Lead>
    <section className="gallery-promo"><span className="card-icon"><Monitor size={21} /></span><div><h2>Render with hayStack</h2><p>Run Barney across two GPUs, verify on one device, or scale out with MPI.</p></div><Cta primary to={href(haystackPath)}>Open guide</Cta></section>
    <DocSection id="gallery" title="Gallery">
      <div className="gallery-filters" aria-label="Filter examples"><ListFilter size={18} />
        {['All', 'Geometry', 'Volumes'].map(item => <button key={item} aria-pressed={filter === item} onClick={() => setFilter(item)}>{item}</button>)}
      </div>
      <ExampleCards items={examples.filter(item => filter === 'All' || item.category === filter)} />
      {filter !== 'Geometry' && <p className="gallery-guide"><a href={href('/docs/volumes', 'example')}>Run the structured-volume example <ArrowRight size={15} /></a></p>}
      <p className="backend-note">Renders from the <a href={`${upstream}/tree/main/samples`}>Barney sample gallery</a>. <a href={`${import.meta.env.BASE_URL}barney-source-license.txt`}>Upstream license</a>.</p>
    </DocSection>
  </>
}

export function Anari() {
  return <>
    <Lead path="/reference/anari">Use Barney as a device in existing ANARI applications. This reference summarizes Barney-specific behavior and points to the upstream API.</Lead>
    <DocSection id="devices" title="Device subtypes">
      <dl className="definition-list"><dt><code>default</code></dt><dd>Standard device for local rendering.</dd><dt><code>autoReplicate</code></dt><dd>Replicate the scene and divide rendering work across available GPUs with a GPU backend.</dd><dt><code>mpi</code></dt><dd>Device for MPI-parallel applications, available when built with MPI.</dd></dl>
      <p>Call <code>anariGetDeviceSubtypes()</code> to query the subtypes exposed by the installed library. See <a href={href('/docs/backends', 'device-probe')}>the device probe</a> for a complete example.</p>
    </DocSection>
    <DocSection id="parameters" title="Barney parameters">
      <p><strong>Renderer:</strong> Set <code>denoise</code> and <code>upscale</code> on the renderer. Backend and build requirements vary; see <a href={href('/docs/frames', 'renderer-parameters')}>renderer settings</a>.</p>
      <p><strong>NanoVDB:</strong> The field accepts Float and quantized Fp4, Fp8, Fp16, and FpN grids. See <a href={href('/docs/volumes', 'nano-vdb')}>NanoVDB grids</a> for the byte layout and filtering rules.</p>
      <p><a href={source('doc/ANARI.md')}>Read the upstream parameter notes <ArrowUpRight size={14} /></a></p>
    </DocSection>
    <DocSection id="extensions" title="Extensions">
      <p>Discover supported extensions at runtime; support depends on the installed build and backend. Refer to the <a href={anariSpec}>Khronos ANARI specification</a> for portable object types, parameters, and lifecycle rules.</p>
    </DocSection>
    <NextLink to="/reference/native">Native API</NextLink>
  </>
}

export function Native() {
  return <>
    <Lead path="/reference/native">Barney also exposes a native C interface. It is separate from the ANARI device API and should not be used interchangeably with it.</Lead>
    <DocSection id="headers" title="Headers and usage">
      <p>The <a href={source('barney/native/include/barney.h')}>native header</a> is the source of truth for API declarations and types. The native guide describes the device, object, and rendering model.</p>
      <Callout>If you are integrating with an ANARI application, start with the <a href={href('/reference/anari')}>ANARI device reference</a>.</Callout>
    </DocSection>
    <DocSection id="upstream" title="Upstream reference">
      <a className="reference-row" href={source('doc/BarneyNative.md')}><BookOpen size={18} /> Barney native API guide <ArrowUpRight size={16} /></a>
      <a className="reference-row" href={source('barney/native/include/barney.h')}><Code2 size={18} /> Public native header <ArrowUpRight size={16} /></a>
    </DocSection>
  </>
}
