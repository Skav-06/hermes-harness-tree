/**
 * javy-route: Desktop half of the Javy Dev "new chat or here?" question.
 *
 * The harness-tree main chat answers a dev task with
 *
 *   Dev task → run it in a `new` chat or `here`?
 *
 *   ::javy-route{title="<gist>"}
 *
 * This plugin renders the directive as two buttons. "New chat" (first, the usual answer: the
 * task gets its own chat and branch) sends `new`, "Here" sends `here`, into the chat that shows
 * the message (host.composer.submit with the card's own sessionId). Typing the word does exactly
 * the same, so nothing depends on this plugin. The javy-task-router gateway plugin handles `new`;
 * the harness handles `here`.
 *
 * Plain uncompiled ESM: imports only @hermes/plugin-sdk, react and react/jsx-runtime.
 * Install: $HERMES_HOME/desktop-plugins/javy-route/plugin.js on the machine running Desktop
 * (native Desktop), and on the Hermes host for its Webapp (deploy/install_hermes_plugins.sh).
 */

import { Button, host, TRANSCRIPT_DIRECTIVE_AREA } from '@hermes/plugin-sdk'
import { useState } from 'react'
import { jsx, jsxs } from 'react/jsx-runtime'

const ID = 'javy-route'
const TITLE_MAX = 60

export const ANSWERS = Object.freeze({ here: 'here', new: 'new' })

const BUTTONS = Object.freeze([
  { answer: ANSWERS.new, label: 'New chat', tip: 'Own chat + branch for this task (or type new)' },
  { answer: ANSWERS.here, label: 'Here', tip: 'Run it in this chat (or type here)', variant: 'outline' }
])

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
    children: BUTTONS.map(button =>
      jsx(
        Button,
        {
          size: 'sm',
          variant: button.variant,
          disabled,
          title: button.tip,
          onClick: () => answer(button.answer),
          children: sent === button.answer ? `✓ ${button.label}` : button.label
        },
        button.answer
      )
    )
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
