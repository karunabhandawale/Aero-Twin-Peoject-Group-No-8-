import React, { Suspense, useState } from 'react'
import { Canvas } from '@react-three/fiber'
import { OrbitControls, Environment, Grid, ContactShadows, Html } from '@react-three/drei'
import TurbineBlade from './components/TurbineBlade'
import './App.css'

function App() {
  const [autoRotate, setAutoRotate] = useState(true)
  const [wireframe, setWireframe] = useState(false)
  const [hovered, setHovered] = useState(false)
  const [bladeColor, setBladeColor] = useState('#3b82f6')
  const [speed, setSpeed] = useState(1)
  const [bladeScale, setBladeScale] = useState(1)
  const [temperature, setTemperature] = useState(20)
  const [exploded, setExploded] = useState(false)
  const [camPos, setCamPos] = useState([2.8, 1.4, 3.8])

  return (
    <div className="app-container">
      <header className="header">
        <div><h1>🔥 AeroTwin</h1><p>Week 1 Pro | Turbine Blade - Full Control | Temp: {temperature}°C</p></div>
        <div className="header-actions">
          <button className={autoRotate ? 'btn active' : 'btn'} onClick={() => setAutoRotate(!autoRotate)}>{autoRotate ? '⏸️ Pause' : '▶️ Rotate'}</button>
          <button className={wireframe ? 'btn active' : 'btn'} onClick={() => setWireframe(!wireframe)}>🕸️ Wireframe</button>
          <button className={exploded ? 'btn active' : 'btn'} onClick={() => setExploded(!exploded)}>💥 Explode</button>
          <div className="badge"><span className="dot"></span> PRO MODE</div>
        </div>
      </header>
      <div className="main-layout">
        <div className="canvas-wrapper">
          <Canvas camera={{ position: camPos, fov: 50 }} shadows>
            <ambientLight intensity={0.6} />
            <directionalLight position={[5, 5, 5]} intensity={1.3} castShadow />
            <Suspense fallback={<Html center>Loading...</Html>}>
              <TurbineBlade autoRotate={autoRotate} showWireframe={wireframe} onHover={setHovered} bladeColor={bladeColor} speed={speed} bladeScale={bladeScale} temperature={temperature} exploded={exploded} />
              <Environment preset="city" />
            </Suspense>
            <Grid infiniteGrid sectionColor="#334155" fadeDistance={15} />
            <ContactShadows position={[0, -2.4, 0]} opacity={0.5} blur={2.5} />
            <OrbitControls enablePan enableZoom enableRotate />
          </Canvas>
          <div className="canvas-label">{hovered ? '👆 Blade var Click kar - Udel!' : '🖱️ Mouse ne firva | Scroll ne Zoom kara'}</div>
        </div>
        <div className="side-panel">
          <h3>🎛️ Full Control Panel</h3>
          <div className="controls-box">
            <b>🎨 Blade Color</b><br />
            <div style={{display:'flex',gap:6,marginTop:6}}>
              {['#3b82f6','#22c55e','#ef4444','#f59e0b','#a855f7','#ec4899'].map(c => (
                <button key={c} onClick={() => setBladeColor(c)} style={{width:28,height:28,borderRadius:'50%',background:c,border:bladeColor===c?'3px solid white':'none',cursor:'pointer'}}></button>
              ))}
            </div><br />
            <b>🎚️ Speed: {speed}x</b><br />
            <input type="range" min="0" max="5" step="0.5" value={speed} onChange={e => setSpeed(Number(e.target.value))} style={{width:'100%'}} /><br />
            <b>🌡️ Temperature: {temperature}°C</b><br />
            <input type="range" min="0" max="100" value={temperature} onChange={e => setTemperature(Number(e.target.value))} style={{width:'100%'}} /><br />
            <b>📏 Size: {bladeScale}x</b><br />
            <input type="range" min="0.5" max="2" step="0.1" value={bladeScale} onChange={e => setBladeScale(Number(e.target.value))} style={{width:'100%'}} /><br /><br />
            <b>📸 Camera</b><br />
            <button className="btn" onClick={() => setCamPos([2.8,1.4,3.8])}>Front</button>{' '}
            <button className="btn" onClick={() => setCamPos([0,5,0.1])}>Top</button>{' '}
            <button className="btn" onClick={() => setCamPos([5,0,0])}>Side</button>
          </div>
          <div className="note"><b>Status:</b><br />Color: {bladeColor}<br />Temp: {temperature}°C - {temperature>66?'🔴 Garam!':temperature>33?'🟡 Madhyam':'🔵 Thand'}</div>
        </div>
      </div>
    </div>
  )
}
export default App