import { Component, type ErrorInfo, type ReactNode } from 'react'
import { LoadError } from '../ui/status'

interface Props {
  children: ReactNode
}

interface State {
  error: Error | null
}

/** Keeps a rendering error inside one view from blanking the whole app. */
export class ViewBoundary extends Component<Props, State> {
  state: State = { error: null }

  static getDerivedStateFromError(error: unknown): State {
    return { error: error instanceof Error ? error : new Error(String(error)) }
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('View failed to render', error, info.componentStack)
  }

  render(): ReactNode {
    if (this.state.error) {
      return <LoadError error={this.state.error} onRetry={() => this.setState({ error: null })} />
    }
    return this.props.children
  }
}
