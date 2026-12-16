/**
 * javy-route: Desktop half of the Javy Dev "do it here or in a new chat?" question.
 *
 * The harness-tree main chat answers a dev task with
 *
 *   Dev task → do it here or in a new chat?
 *
 *   ::javy-route{title="<gist>"}
 *
 *   Reply `here` or `new`.
 *
 * This plugin renders the directive as two buttons. "Here" sends `here`, "New chat" sends
 * `new`, into the chat that shows the message (host.composer.submit with the card's own
 * sessionId). Typing the word does exactly the same, so nothing depends on this plugin.
 * The javy-task-router gateway plugin handles `new`; the harness handles `here`.
 *
 * Plain uncompiled ESM: imports only @hermes/plugin-sdk, react and react/jsx-runtime.
 * Install: $HERMES_HOME/desktop-plugins/javy-route/plugin.js on the machine running Desktop.
 */

import { Button, host, TRANSCRIPT_DIRECTIVE_AREA } from '@hermes/plugin-sdk'
import { useState } from 'react'
import { jsx, jsxs } from 'react/jsx-runtime'

const ID = 'javy-route'
const TITLE_MAX = 60

export const ANSWERS = Object.freeze({ here: 'here', new: 'new' })

/** Attributes are untrusted model output: keep a short single-line title or nothing. */
export function cleanTitle(raw) {
  if (typeof raw !== 'string') {
    return ''
  }

  const title = raw
    .replace(/[\u0000-\u001f\u007f"'{}`]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()

  return title.length > TITLE_MAX ? `${title.slice(0, TITLE_MAX - 1)}…` : title
}

/** Send one answer into the card's own chat; false when that chat has no visible composer. */
export function sendAnswer(sessionId, answer) {
  if (answer !== ANSWERS.here && answer !== ANSWERS.new) {
    return false
  }

  // Older hosts pass no sessionId (undefined): null addresses the active composer.
  return host.composer.submit(sessionId ?? null, answer) === true
}

export function RouteButtons({ attrs, sessionId, streaming }) {
  const [sent, setSent] = useState(null)
  const title = cleanTitle(attrs?.title)
  const disabled = Boolean(streaming || sent)

  const answer = value => {
    if (disabled) {
      return
    }

    if (sendAnswer(sessionId, value)) {
      setSent(value)
    } else {
      host.notify({ kind: 'warning', message: 'Open this chat to answer' })
    }
  }

  return jsxs('div', {
    className: 'my-1 flex flex-wrap items-center gap-2',
    'data-javy-route': sent ?? 'open',
    title: title || undefined,
    children: [
      jsx(Button, {
        size: 'sm',
        disabled,
        onClick: () => answer(ANSWERS.here),
        children: 'Here'
      }),
      jsx(Button, {
        size: 'sm',
        variant: 'outline',
        disabled,
        onClick: () => answer(ANSWERS.new),
        children: 'New chat'
      })
    ]
  })
}

export default {
  id: ID,
  name: 'Javy route',
  register(ctx) {
    ctx.register({
      id: 'route',
      area: TRANSCRIPT_DIRECTIVE_AREA,
      data: {
        name: 'javy-route',
        render: props => jsx(RouteButtons, props)
      }
    })
  }
}
