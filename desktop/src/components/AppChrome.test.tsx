import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import logoMark from '../assets/selective-hearing-mark.svg'
import { AppChrome } from './AppChrome'

describe('AppChrome', () => {
  it('uses the Selective Hearing waveform-S brand mark', () => {
    render(<AppChrome />)

    expect(screen.getByTestId('brand-logo')).toHaveAttribute('src', logoMark)
  })
})
