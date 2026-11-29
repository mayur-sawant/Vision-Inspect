import { useRef, useState } from 'react';
import Icon from './Icon';
import { ACCEPTED_TYPES, MAX_UPLOAD_MB } from '../utils/validation';

export default function Dropzone({ onFile, previewUrl, scanning, fileName, onClear }) {
  const input = useRef(null);
  const [drag, setDrag] = useState(false);

  const pick = (files) => {
    if (files && files[0]) onFile(files[0]);
  };

  return (
    <div
      className={`dropzone ${drag ? 'drag' : ''} ${previewUrl ? 'has-preview' : ''}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDrag(true);
      }}
      onDragLeave={() => setDrag(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDrag(false);
        pick(e.dataTransfer.files);
      }}
      onClick={() => !previewUrl && input.current?.click()}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && input.current?.click()}
      aria-label="Upload product image"
    >
      <span className="corner tl" />
      <span className="corner tr" />
      <span className="corner bl" />
      <span className="corner br" />
      <input
        ref={input}
        type="file"
        accept={ACCEPTED_TYPES.join(',')}
        hidden
        data-testid="file-input"
        onChange={(e) => {
          pick(e.target.files);
          e.target.value = '';
        }}
      />
      {previewUrl ? (
        <div className="preview">
          <img src={previewUrl} alt="Selected product" />
          {scanning && (
            <>
              <div className="scanline" />
              <div className="scan-grid" />
            </>
          )}
          <div className="preview-bar">
            <span className="mono tiny ellipsis">{fileName}</span>
            {!scanning && (
              <div className="row gap-s">
                <button type="button" className="btn btn-ghost btn-s" onClick={(e) => { e.stopPropagation(); input.current?.click(); }}>
                  Replace
                </button>
                <button type="button" className="btn btn-ghost btn-s" onClick={(e) => { e.stopPropagation(); onClear(); }}>
                  <Icon name="x" size={14} /> Clear
                </button>
              </div>
            )}
          </div>
        </div>
      ) : (
        <div className="drop-inner">
          <div className="drop-icon">
            <Icon name="upload" size={28} />
          </div>
          <div className="drop-title">Drop a product image here</div>
          <div className="drop-sub">
            or <span className="link">browse files</span> · JPEG, PNG, WebP · up to {MAX_UPLOAD_MB} MB
          </div>
        </div>
      )}
    </div>
  );
}
