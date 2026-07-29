import logoMark from '../assets/selective-hearing-mark.svg'

interface AppChromeProps {
  onHome?: () => void
}

export function AppChrome({ onHome }: AppChromeProps) {
  return (
    <header className="app-chrome" data-tauri-drag-region>
      <button className="brand" type="button" onClick={onHome} disabled={!onHome}>
        <span className="brand-mark">
          <img data-testid="brand-logo" src={logoMark} alt="" />
        </span>
        <span>Selective Hearing</span>
      </button>
      <div className="chrome-spacer" data-tauri-drag-region />
    </header>
  )
}
