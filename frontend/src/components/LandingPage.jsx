import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { ArrowRight, Layers, Box } from 'lucide-react';

const STATUS = {
  connected: { dot: 'bg-emerald-400', label: 'Model ready' },
  offline: { dot: 'bg-red-400', label: 'Backend offline' },
  connecting: { dot: 'bg-amber-400', label: 'Connecting' },
};

const HOW_IT_WORKS = [
  {
    title: 'Drop in one photo',
    body: 'A plain PNG, JPEG or WebP of a plane, a car or a chair. No turntable, no second angle, no studio.',
  },
  {
    title: 'Get a 3D mesh back',
    body: 'The model starts from a sphere and bends it into the shape in your photo. You can spin it right away.',
  },
  {
    title: 'Place it in a scene',
    body: 'Line up several models, change the lighting, then save a PNG or export the whole scene as one GLB.',
  },
];

const STUDIO = [
  {
    title: 'Several models, one scene',
    body: 'Planes, cars and chairs side by side, each with its own visibility toggle.',
  },
  {
    title: 'Move things by number',
    body: 'Drag to position, or type exact coordinates. Models snap to the floor.',
  },
  {
    title: 'Five lighting setups',
    body: 'Studio, living room, office, showroom and outdoor. One click each.',
  },
  {
    title: 'Save, undo, export',
    body: 'Reload a layout later, step back through edits, and export GLB, OBJ or PNG.',
  },
];

const FAQ = [
  {
    q: 'What is Pixel2Mesh Studio?',
    a: 'A web app that turns a single photo into a 3D mesh. It runs a Pixel2Mesh model (ECCV 2018) on our backend and shows the result in a viewer and scene editor in your browser.',
  },
  {
    q: 'What can I upload?',
    a: 'Photos of airplanes, cars and chairs. The model was trained on those three categories from ShapeNet, so other objects will come out wrong.',
  },
  {
    q: 'Will the back of the object be accurate?',
    a: 'It is a best guess. One photo cannot show the hidden side, so the model fills it in from what it learned about that kind of object. Clear, side-on shots with a plain background work best.',
  },
  {
    q: 'How long does it take?',
    a: 'Seconds. Once the backend shows "Model ready", the mesh comes back almost as soon as the upload finishes.',
  },
  {
    q: 'What can I export?',
    a: 'A single model as GLB or OBJ, a scene as one combined GLB, and still images as PNG.',
  },
  {
    q: 'Do I need a 3D background?',
    a: 'No. If you can upload a photo, you can use it.',
  },
];

export default function LandingPage({ onStartModeling, onOpenStudio, serverStatus }) {
  const canvasHostRef = useRef(null);
  const status = STATUS[serverStatus] || STATUS.connecting;

  useEffect(() => {
    const container = canvasHostRef.current;
    if (!container) return;

    const width = container.clientWidth || 480;
    const height = container.clientHeight || 480;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(38, width / height, 0.1, 50);
    camera.position.set(0, 0.35, 3.8);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.95;

    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    scene.add(new THREE.AmbientLight(0xffffff, 0.45));

    const keyLight = new THREE.DirectionalLight(0xf8fafc, 1.8);
    keyLight.position.set(3, 4, 4);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x3b82f6, 0.9);
    rimLight.position.set(-4, -2, -3);
    scene.add(rimLight);

    const group = new THREE.Group();
    scene.add(group);

    // Solid mesh: the "result"
    const coreGeo = new THREE.IcosahedronGeometry(1.05, 3);
    const coreMat = new THREE.MeshStandardMaterial({
      color: 0xa8a29e,
      roughness: 0.78,
      metalness: 0.08,
      flatShading: true,
    });
    const coreMesh = new THREE.Mesh(coreGeo, coreMat);
    group.add(coreMesh);

    // Wireframe: the starting sphere the model deforms
    const cageGeo = new THREE.IcosahedronGeometry(1.18, 2);
    const cageMat = new THREE.MeshBasicMaterial({
      color: 0x3b82f6,
      wireframe: true,
      transparent: true,
      opacity: 0.28,
    });
    const cageMesh = new THREE.Mesh(cageGeo, cageMat);
    group.add(cageMesh);

    const ringGeo = new THREE.RingGeometry(1.48, 1.495, 96);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x475569,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.45,
    });
    const ringMesh = new THREE.Mesh(ringGeo, ringMat);
    ringMesh.rotation.x = Math.PI / 2.35;
    group.add(ringMesh);

    let targetRotX = 0.2;
    let targetRotY = 0;
    const handlePointerMove = (e) => {
      const rect = container.getBoundingClientRect();
      const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      const ny = ((e.clientY - rect.top) / rect.height) * 2 - 1;
      targetRotY = nx * 0.45;
      targetRotX = 0.2 + ny * 0.25;
    };
    container.addEventListener('pointermove', handlePointerMove);

    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = entry.contentRect.width;
        const h = entry.contentRect.height;
        if (w > 0 && h > 0) {
          camera.aspect = w / h;
          camera.updateProjectionMatrix();
          renderer.setSize(w, h);
        }
      }
    });
    resizeObserver.observe(container);

    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

    let animId;
    let spin = 0;
    const animate = () => {
      animId = requestAnimationFrame(animate);
      if (!prefersReduced) spin += 0.0035;
      group.rotation.y += (spin + targetRotY - group.rotation.y) * 0.05;
      group.rotation.x += (targetRotX - group.rotation.x) * 0.05;
      cageMesh.rotation.y = -spin * 0.4;
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(animId);
      resizeObserver.disconnect();
      container.removeEventListener('pointermove', handlePointerMove);
      coreGeo.dispose();
      coreMat.dispose();
      cageGeo.dispose();
      cageMat.dispose();
      ringGeo.dispose();
      ringMat.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col selection:bg-blue-600 selection:text-white">
      {/* Header */}
      <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-slate-950/85 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-7 h-7 rounded-lg bg-slate-900 border border-slate-700 flex items-center justify-center">
              <Box className="w-3.5 h-3.5 text-blue-400" aria-hidden="true" />
            </div>
            <span className="text-sm font-semibold tracking-tight text-slate-100">
              Pixel2Mesh Studio
            </span>
          </div>

          <nav className="flex items-center gap-6 text-sm text-slate-400">
            <a href="#how" className="hidden md:inline hover:text-white transition-colors">
              How it works
            </a>
            <a href="#studio" className="hidden md:inline hover:text-white transition-colors">
              Studio
            </a>
            <a href="#questions" className="hidden md:inline hover:text-white transition-colors">
              Questions
            </a>

            <span className="hidden sm:flex items-center gap-2 text-xs text-slate-400">
              <span className={`w-1.5 h-1.5 rounded-full ${status.dot}`} aria-hidden="true" />
              {status.label}
            </span>

            <button
              type="button"
              onClick={onStartModeling}
              className="px-3.5 py-1.5 rounded-lg bg-slate-100 hover:bg-white text-slate-950 text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
            >
              Open app
            </button>
          </nav>
        </div>
      </header>

      {/* Hero */}
      <section className="max-w-7xl w-full mx-auto px-6 py-12 lg:py-0 lg:min-h-[calc(100vh-4rem)] flex items-center">
        <div className="w-full grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-12 items-center">
          <div className="lg:col-span-6 flex flex-col gap-7">
            <h1 className="text-5xl sm:text-6xl lg:text-7xl font-semibold tracking-tight leading-[1.02] text-white">
              One photo.
              <br />
              <span className="text-slate-400">Full 3D.</span>
            </h1>

            <p className="text-base sm:text-lg text-slate-400 leading-relaxed max-w-md">
              Upload a picture of a plane, a car or a chair. Pixel2Mesh Studio builds the 3D model,
              then lets you light it, arrange it and export it.
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <button
                type="button"
                onClick={onStartModeling}
                className="px-5 py-3 rounded-xl bg-slate-100 hover:bg-white text-slate-950 text-sm font-semibold flex items-center gap-2.5 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
              >
                <span>Turn a photo into 3D</span>
                <ArrowRight className="w-4 h-4" aria-hidden="true" />
              </button>

              <button
                type="button"
                onClick={onOpenStudio}
                className="px-5 py-3 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-700/80 text-slate-200 text-sm font-semibold flex items-center gap-2 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
              >
                <Layers className="w-4 h-4 text-blue-400" aria-hidden="true" />
                <span>Open the studio</span>
              </button>
            </div>

            <p className="text-sm text-slate-500">
              Works on airplanes, cars and chairs. Exports GLB, OBJ and PNG.
            </p>
          </div>

          <div className="lg:col-span-6">
            <div className="relative w-full aspect-square max-h-[500px] rounded-2xl border border-slate-800 bg-slate-900/40 overflow-hidden">
              <div
                aria-hidden="true"
                className="absolute inset-0 opacity-[0.07] pointer-events-none"
                style={{
                  backgroundImage:
                    'linear-gradient(to right, #94a3b8 1px, transparent 1px), linear-gradient(to bottom, #94a3b8 1px, transparent 1px)',
                  backgroundSize: '36px 36px',
                }}
              />
              <div ref={canvasHostRef} className="w-full h-full relative z-10" />
              <p className="absolute bottom-4 left-4 z-20 pointer-events-none text-xs text-slate-500">
                A sphere, bent into shape. Move your cursor to look around.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* How it works */}
      <section id="how" className="border-t border-slate-800/80">
        <div className="max-w-7xl mx-auto px-6 py-16 lg:py-24">
          <h2 className="text-3xl sm:text-4xl font-semibold tracking-tight text-white max-w-xl">
            Photo in, model out.
          </h2>
          <p className="mt-3 text-base text-slate-400 max-w-lg">
            Three steps, and the second one takes seconds.
          </p>

          <ol className="mt-12 grid grid-cols-1 md:grid-cols-3 gap-px bg-slate-800 border border-slate-800 rounded-2xl overflow-hidden">
            {HOW_IT_WORKS.map((item, i) => (
              <li key={item.title} className="bg-slate-950 p-7 flex flex-col gap-3">
                <span className="text-sm text-blue-400">Step {i + 1}</span>
                <h3 className="text-xl font-semibold text-white">{item.title}</h3>
                <p className="text-sm text-slate-400 leading-relaxed">{item.body}</p>
              </li>
            ))}
          </ol>
        </div>
      </section>

      {/* Studio */}
      <section id="studio" className="border-t border-slate-800/80 bg-slate-900/20">
        <div className="max-w-7xl mx-auto px-6 py-16 lg:py-24 grid grid-cols-1 lg:grid-cols-12 gap-12 items-start">
          <div className="lg:col-span-5 flex flex-col gap-4">
            <h2 className="text-3xl sm:text-4xl font-semibold tracking-tight text-white">
              Then build the whole scene.
            </h2>
            <p className="text-base text-slate-400 leading-relaxed max-w-md">
              Every model you generate goes into the studio. Arrange them, light them and export
              them without leaving the browser.
            </p>
          </div>

          <dl className="lg:col-span-7 grid grid-cols-1 sm:grid-cols-2 gap-x-10 gap-y-8">
            {STUDIO.map((item) => (
              <div key={item.title} className="border-t border-slate-800 pt-4">
                <dt className="text-base font-medium text-slate-100">{item.title}</dt>
                <dd className="mt-1.5 text-sm text-slate-400 leading-relaxed">{item.body}</dd>
              </div>
            ))}
          </dl>
        </div>
      </section>

      {/* Honest scope */}
      <section className="border-t border-slate-800/80">
        <div className="max-w-7xl mx-auto px-6 py-16 lg:py-24 grid grid-cols-1 lg:grid-cols-12 gap-12">
          <div className="lg:col-span-5">
            <h2 className="text-3xl sm:text-4xl font-semibold tracking-tight text-white">
              Three objects, done properly.
            </h2>
          </div>
          <ul className="lg:col-span-7 flex flex-col gap-6 text-base text-slate-400 leading-relaxed">
            <li>
              <span className="text-slate-100 font-medium">Trained on planes, cars and chairs.</span>{' '}
              The model learned these categories from ShapeNet, so it knows what they should look
              like.
            </li>
            <li>
              <span className="text-slate-100 font-medium">The hidden side is a guess.</span> One
              photo can&apos;t show the back, so the model fills it in from experience. Clear,
              side-on shots on a plain background give the best results.
            </li>
            <li>
              <span className="text-slate-100 font-medium">Other objects won&apos;t work yet.</span>{' '}
              A mug or a shoe will come out as a blob that looks like one of the three.
            </li>
          </ul>
        </div>
      </section>

      {/* FAQ */}
      <section id="questions" className="border-t border-slate-800/80 bg-slate-900/20">
        <div className="max-w-3xl mx-auto px-6 py-16 lg:py-24">
          <h2 className="text-3xl sm:text-4xl font-semibold tracking-tight text-white">
            Questions
          </h2>
          <div className="mt-10 divide-y divide-slate-800 border-y border-slate-800">
            {FAQ.map((item) => (
              <details key={item.q} className="group py-5">
                <summary className="flex items-center justify-between gap-4 cursor-pointer list-none text-base font-medium text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 rounded">
                  <span>{item.q}</span>
                  <span
                    aria-hidden="true"
                    className="text-slate-500 text-xl leading-none transition-transform group-open:rotate-45"
                  >
                    +
                  </span>
                </summary>
                <p className="mt-3 text-sm text-slate-400 leading-relaxed max-w-2xl">{item.a}</p>
              </details>
            ))}
          </div>
        </div>
      </section>

      {/* Closing CTA */}
      <section className="border-t border-slate-800/80">
        <div className="max-w-7xl mx-auto px-6 py-20 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-8">
          <h2 className="text-3xl sm:text-5xl font-semibold tracking-tight text-white leading-tight max-w-xl">
            Got a photo? You&apos;re one upload from a 3D model.
          </h2>

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={onStartModeling}
              className="px-5 py-3 rounded-xl bg-slate-100 hover:bg-white text-slate-950 text-sm font-semibold flex items-center gap-2 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
            >
              <span>Turn a photo into 3D</span>
              <ArrowRight className="w-4 h-4" aria-hidden="true" />
            </button>
            <button
              type="button"
              onClick={onOpenStudio}
              className="px-5 py-3 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-700/80 text-slate-200 text-sm font-semibold flex items-center gap-2 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
            >
              <Layers className="w-4 h-4 text-blue-400" aria-hidden="true" />
              <span>Open the studio</span>
            </button>
          </div>
        </div>
      </section>

      <footer className="border-t border-slate-800/80 bg-slate-950 py-6 px-6 text-center text-xs text-slate-500">
        Pixel2Mesh Studio. Based on &ldquo;Pixel2Mesh: Generating 3D Mesh Models from Single RGB
        Images&rdquo; (ECCV 2018).
      </footer>
    </div>
  );
}