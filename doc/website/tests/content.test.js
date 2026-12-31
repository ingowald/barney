import assert from 'node:assert/strict'
import { test } from 'node:test'
import { buildHaystack, buildHaystackMpi, buildRecipe, haystackModes, haystackPath, href, pages, readRoute, recipes, runHaystack, runHaystackMpi, runHaystackMultiGpu, searchDocs, sections, viewHaystack } from '../src/content.js'

test('every documented page and section round-trips through a static-site hash', () => {
  for (const path of Object.keys(pages)) {
    const mode = path === haystackPath ? 'multi-gpu' : null
    assert.deepEqual(readRoute(href(path)), { path, section: null, mode })
    for (const [section] of sections[path]) assert.deepEqual(readRoute(href(path, section)), { path, section, mode })
  }
  for (const unknown of ['', '#/missing', '#__proto__', '#toString']) assert.equal(readRoute(unknown).path, '/')
})

test('search surfaces page and section matches and handles empty queries', () => {
  assert.equal(searchDocs('  structured  ')[0].path, '/docs/volumes')
  assert.equal(searchDocs('zz-no-match-zz').length, 0)
  assert.equal(searchDocs('  MPI  ')[0].mode, 'mpi')
  assert.ok(searchDocs('first frame').some(result => result.path === '/tutorials/first-frame'))
  assert.equal(searchDocs('hayStack')[0].path, haystackPath)
  assert.ok(searchDocs(' OptIX CMake ').some(result => result.path === '/installation'))
  assert.ok(searchDocs('   ').length > 0)
})

test('technical topics are searchable under both ANARI names and task-oriented headings', () => {
  assert.deepEqual(searchDocs('nanovdb grids')[0], {
    path: '/docs/volumes', id: 'nano-vdb', title: 'NanoVDB grids', group: 'Volumes and transfer functions',
  })
  for (const [query, path] of [
    ['cuda-aware', '/docs/parallel'],
    ['unitDistance', '/docs/volumes'],
    ['sampleLimit', '/docs/frames'],
    ['image2d', '/docs/geometry'],
    ['device probe', '/docs/backends'],
  ]) assert.ok(searchDocs(query).some(entry => entry.path === path), query)
})

test('each backend uses an independent build directory and the SDK prefix', () => {
  for (const [backend, { key, flags }] of Object.entries(recipes)) {
    const code = buildRecipe(backend, true)
    assert.ok(code.includes(`cmake -S barney -B barney-${key}-build`))
    assert.ok(code.includes(flags))
    assert.match(code, /^git clone --recurse-submodules https:\/\/github\.com\/NVIDIA\/barney\.git\n/)
    assert.doesNotMatch(code, /\bcheckout\b/)
    assert.ok(code.includes('-DCMAKE_PREFIX_PATH="$PREFIX"'))
  }
  assert.ok(!buildRecipe('CPU / Embree').includes('git clone'))
})

test('hayStack modes are shareable and old tutorial bookmarks land in the new guide', () => {
  for (const mode of Object.keys(haystackModes)) {
    assert.deepEqual(readRoute(href(haystackPath, 'run', mode)), { path: haystackPath, section: 'run', mode })
  }
  assert.deepEqual(readRoute('#/tutorials/haystack?section=offline'), { path: haystackPath, section: 'run', mode: 'single-device' })
  assert.deepEqual(readRoute('#/tutorials/multi-gpu?section=mpi'), { path: haystackPath, section: 'run', mode: 'mpi' })
})

test('hayStack runs the same partitionable scene across the documented modes', () => {
  assert.match(buildHaystack, /git clone --recurse-submodules https:\/\/github\.com\/ingowald\/hayStack\.git\n/)
  assert.doesNotMatch(buildHaystack, /\bcheckout\b/)
  assert.match(buildHaystack, /-DHS_VIEWER=OFF.*-DHS_CLIENT_SERVER=OFF/)
  assert.match(runHaystackMultiGpu, /HS_CUDA_DEVICES=0,1 .*hsOffline -dp -ndg 2/)
  assert.match(buildHaystackMpi, /-DHS_MPI=ON/)
  assert.match(runHaystackMpi, /mpirun -n 2 .*haystack-mpi\/hsOffline -dp -ndg 2/)
  assert.match(viewHaystack, /hsViewer -dp -ndg 2/)
  for (const code of [runHaystack, runHaystackMultiGpu, runHaystackMpi, viewHaystack]) {
    assert.ok(code.includes("'materialsTest://100@grid'"))
  }
})
