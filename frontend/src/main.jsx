import React, { lazy, Suspense } from 'react';
import { createRoot } from 'react-dom/client';
import '@fontsource-variable/inter/index.css';
import '@fontsource-variable/jetbrains-mono/index.css';
import './styles.css';
import Console from './console/Console';

const Local =
  import.meta.env.VITE_PUBLIC_DEMO === 'true'
    ? null
    : lazy(() => import('./App'));
const local =
  import.meta.env.VITE_PUBLIC_DEMO !== 'true' && location.pathname === '/local';
createRoot(document.getElementById('root')).render(
  local ? (
    <Suspense fallback="Loading local tools…">
      <Local />
    </Suspense>
  ) : (
    <Console />
  ),
);
