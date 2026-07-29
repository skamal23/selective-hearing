import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { HomeScreen } from './HomeScreen'

describe('HomeScreen', () => {
  it('keeps import primary while recent projects reopen in one action', () => {
    const chooseVideo = vi.fn()
    const openRecent = vi.fn()
    render(
      <HomeScreen
        recentProjects={[
          {
            manifestPath: '/tmp/interview/manifest.json',
            title: 'Studio Interview',
            durationSeconds: 167,
            voiceCount: 3,
            thumbnailPath: null,
            modifiedNs: 1,
          },
        ]}
        selectedVideo={null}
        onChooseVideo={chooseVideo}
        onOpenRecent={openRecent}
        onPrepare={vi.fn()}
        mediaUrl={(path) => path ?? ''}
      />,
    )

    expect(screen.getByRole('heading', { name: 'Hear one voice.' })).toBeInTheDocument()
    expect(screen.getByTestId('home-shader')).toBeInTheDocument()
    expect(screen.queryByText(/private, local voice focus/i)).not.toBeInTheDocument()
    expect(screen.queryByText('Ready')).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Choose a video' }))
    expect(chooseVideo).toHaveBeenCalledOnce()
    fireEvent.click(screen.getByRole('button', { name: /Studio Interview/ }))
    expect(openRecent).toHaveBeenCalledWith('/tmp/interview/manifest.json')
  })
})
