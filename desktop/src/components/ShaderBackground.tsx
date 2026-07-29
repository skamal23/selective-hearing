import { useEffect, useRef } from 'react'

const vertexShader = `
attribute vec2 a_position;

void main() {
  gl_Position = vec4(a_position, 0.0, 1.0);
}
`

const fragmentShader = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif

uniform vec2 u_resolution;
uniform vec2 u_pointer;
uniform float u_time;
uniform float u_pointer_strength;

float softField(vec2 point, vec2 center, float radius) {
  float distanceFromCenter = length(point - center);
  return 1.0 - smoothstep(0.0, radius, distanceFromCenter);
}

void main() {
  vec2 uv = gl_FragCoord.xy / u_resolution;
  vec2 point = uv - 0.5;
  point.x *= u_resolution.x / u_resolution.y;

  float time = u_time;
  vec2 fieldOne = vec2(
    -0.28 + sin(time * 0.31) * 0.15,
    0.12 + cos(time * 0.23) * 0.12
  );
  vec2 fieldTwo = vec2(
    0.34 + cos(time * 0.19) * 0.16,
    -0.08 + sin(time * 0.27) * 0.14
  );
  vec2 fieldThree = vec2(
    sin(time * 0.17) * 0.20,
    0.34 + cos(time * 0.29) * 0.08
  );

  float lavender = softField(point, fieldOne, 0.78);
  float blue = softField(point, fieldTwo, 0.70);
  float silver = softField(point, fieldThree, 0.62);

  vec3 color = vec3(0.045, 0.047, 0.063);
  color += vec3(0.20, 0.14, 0.31) * lavender * 0.58;
  color += vec3(0.08, 0.15, 0.25) * blue * 0.42;
  color += vec3(0.16, 0.16, 0.21) * silver * 0.25;

  vec2 pointer = u_pointer - 0.5;
  pointer.x *= u_resolution.x / u_resolution.y;
  float pointerGlow = softField(point, pointer, 0.30) * u_pointer_strength;
  color += vec3(0.23, 0.17, 0.34) * pointerGlow * 0.28;

  float vignette = smoothstep(0.90, 0.18, length(point));
  color *= 0.72 + vignette * 0.28;

  gl_FragColor = vec4(color, 1.0);
}
`

function compileShader(
  context: WebGLRenderingContext,
  type: number,
  source: string,
) {
  const shader = context.createShader(type)
  if (!shader) throw new Error('Could not create a WebGL shader')

  context.shaderSource(shader, source)
  context.compileShader(shader)
  if (!context.getShaderParameter(shader, context.COMPILE_STATUS)) {
    const message = context.getShaderInfoLog(shader) ?? 'Unknown shader error'
    context.deleteShader(shader)
    throw new Error(message)
  }
  return shader
}

function createProgram(context: WebGLRenderingContext) {
  const vertex = compileShader(context, context.VERTEX_SHADER, vertexShader)
  const fragment = compileShader(context, context.FRAGMENT_SHADER, fragmentShader)
  const program = context.createProgram()
  if (!program) throw new Error('Could not create a WebGL program')

  context.attachShader(program, vertex)
  context.attachShader(program, fragment)
  context.linkProgram(program)
  context.deleteShader(vertex)
  context.deleteShader(fragment)
  if (!context.getProgramParameter(program, context.LINK_STATUS)) {
    const message = context.getProgramInfoLog(program) ?? 'Unknown program error'
    context.deleteProgram(program)
    throw new Error(message)
  }
  return program
}

export function ShaderBackground({ className }: { className?: string }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return

    const context = canvas.getContext('webgl', {
      alpha: false,
      antialias: false,
      depth: false,
      powerPreference: 'low-power',
    })
    if (!context) return

    let program: WebGLProgram
    try {
      program = createProgram(context)
    } catch (error) {
      console.warn('Ambient background could not start', error)
      return
    }

    const buffer = context.createBuffer()
    if (!buffer) {
      context.deleteProgram(program)
      return
    }

    context.bindBuffer(context.ARRAY_BUFFER, buffer)
    context.bufferData(
      context.ARRAY_BUFFER,
      new Float32Array([-1, -1, 3, -1, -1, 3]),
      context.STATIC_DRAW,
    )
    context.useProgram(program)

    const position = context.getAttribLocation(program, 'a_position')
    const resolution = context.getUniformLocation(program, 'u_resolution')
    const pointer = context.getUniformLocation(program, 'u_pointer')
    const time = context.getUniformLocation(program, 'u_time')
    const pointerStrength = context.getUniformLocation(program, 'u_pointer_strength')

    context.enableVertexAttribArray(position)
    context.vertexAttribPointer(position, 2, context.FLOAT, false, 0, 0)

    const reducedMotion = window.matchMedia(
      '(prefers-reduced-motion: reduce)',
    ).matches
    const startedAt = performance.now()
    let animationFrame = 0
    let visible = document.visibilityState === 'visible'
    let inViewport = true
    let targetX = 0.5
    let targetY = 0.5
    let currentX = 0.5
    let currentY = 0.5
    let targetStrength = 0
    let currentStrength = 0

    const resize = () => {
      const bounds = canvas.getBoundingClientRect()
      const deviceScale = Math.min(window.devicePixelRatio || 1, 1.5)
      const rawWidth = Math.max(1, Math.round(bounds.width * deviceScale))
      const rawHeight = Math.max(1, Math.round(bounds.height * deviceScale))
      const renderScale = Math.min(
        1,
        Math.sqrt(1_500_000 / (rawWidth * rawHeight)),
      )
      const width = Math.max(1, Math.round(rawWidth * renderScale))
      const height = Math.max(1, Math.round(rawHeight * renderScale))
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width
        canvas.height = height
        context.viewport(0, 0, width, height)
      }
    }

    const render = (now: number) => {
      animationFrame = 0
      if (!visible || !inViewport) return

      resize()
      currentX += (targetX - currentX) * 0.08
      currentY += (targetY - currentY) * 0.08
      currentStrength += (targetStrength - currentStrength) * 0.08

      context.uniform2f(resolution, canvas.width, canvas.height)
      context.uniform2f(pointer, currentX, currentY)
      context.uniform1f(time, reducedMotion ? 0 : (now - startedAt) / 1000)
      context.uniform1f(pointerStrength, currentStrength)
      context.drawArrays(context.TRIANGLES, 0, 3)

      if (
        !reducedMotion ||
        Math.abs(targetX - currentX) > 0.001 ||
        Math.abs(targetY - currentY) > 0.001 ||
        Math.abs(targetStrength - currentStrength) > 0.001
      ) {
        animationFrame = requestAnimationFrame(render)
      }
    }

    const requestRender = () => {
      if (!animationFrame && visible && inViewport) {
        animationFrame = requestAnimationFrame(render)
      }
    }

    const onPointerMove = (event: PointerEvent) => {
      const bounds = canvas.getBoundingClientRect()
      if (!bounds.width || !bounds.height) return
      targetX = (event.clientX - bounds.left) / bounds.width
      targetY = 1 - (event.clientY - bounds.top) / bounds.height
      targetStrength = 1
      requestRender()
    }
    const onPointerLeave = () => {
      targetStrength = 0
      requestRender()
    }
    const onVisibilityChange = () => {
      visible = document.visibilityState === 'visible'
      requestRender()
    }

    const resizeObserver = new ResizeObserver(requestRender)
    resizeObserver.observe(canvas)
    const intersectionObserver = new IntersectionObserver(([entry]) => {
      inViewport = entry?.isIntersecting ?? true
      requestRender()
    })
    intersectionObserver.observe(canvas)
    window.addEventListener('pointermove', onPointerMove, { passive: true })
    window.addEventListener('blur', onPointerLeave)
    document.addEventListener('visibilitychange', onVisibilityChange)
    requestRender()

    return () => {
      cancelAnimationFrame(animationFrame)
      resizeObserver.disconnect()
      intersectionObserver.disconnect()
      window.removeEventListener('pointermove', onPointerMove)
      window.removeEventListener('blur', onPointerLeave)
      document.removeEventListener('visibilitychange', onVisibilityChange)
      context.deleteBuffer(buffer)
      context.deleteProgram(program)
      context.getExtension('WEBGL_lose_context')?.loseContext()
    }
  }, [])

  return (
    <canvas
      ref={canvasRef}
      className={className}
      data-testid="home-shader"
      style={{ display: 'block', width: '100%', height: '100%' }}
    />
  )
}
