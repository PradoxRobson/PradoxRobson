import React, { useState, useEffect, useCallback } from 'react';
import { Slider } from '@/components/ui/slider';
import { Button } from '@/components/ui/button';
import { 
  CaretLeft, 
  CaretRight, 
  Play, 
  Pause,
  SkipBack,
  SkipForward
} from '@phosphor-icons/react';

export function SliceViewer({
  totalSlices,
  currentSlice,
  onSliceChange,
  imageData,
  label,
  labelColor = '#F5D000',
  showControls = true,
  autoPlaySpeed = 200
}) {
  const [isPlaying, setIsPlaying] = useState(false);
  
  // Auto-play through slices
  useEffect(() => {
    let interval;
    if (isPlaying && totalSlices > 1) {
      interval = setInterval(() => {
        onSliceChange((currentSlice + 1) % totalSlices);
      }, autoPlaySpeed);
    }
    return () => clearInterval(interval);
  }, [isPlaying, currentSlice, totalSlices, onSliceChange, autoPlaySpeed]);
  
  const handlePrevSlice = useCallback(() => {
    onSliceChange(Math.max(0, currentSlice - 1));
  }, [currentSlice, onSliceChange]);
  
  const handleNextSlice = useCallback(() => {
    onSliceChange(Math.min(totalSlices - 1, currentSlice + 1));
  }, [currentSlice, totalSlices, onSliceChange]);
  
  const handleFirstSlice = useCallback(() => {
    onSliceChange(0);
  }, [onSliceChange]);
  
  const handleLastSlice = useCallback(() => {
    onSliceChange(totalSlices - 1);
  }, [totalSlices, onSliceChange]);
  
  // Keyboard navigation
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'ArrowLeft') handlePrevSlice();
      if (e.key === 'ArrowRight') handleNextSlice();
      if (e.key === ' ') {
        e.preventDefault();
        setIsPlaying(p => !p);
      }
    };
    
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [handlePrevSlice, handleNextSlice]);
  
  return (
    <div className="flex flex-col h-full">
      {/* Image display */}
      <div className="flex-1 relative bg-black flex items-center justify-center overflow-hidden">
        {imageData ? (
          <img 
            src={`data:image/png;base64,${imageData}`}
            alt={`${label} Slice ${currentSlice + 1}`}
            className="max-w-full max-h-full object-contain"
            style={{ imageRendering: 'pixelated' }}
          />
        ) : (
          <div className="text-gray-600 font-mono text-sm">
            No image data
          </div>
        )}
        
        {/* Label badge */}
        {label && (
          <div 
            className="absolute top-2 left-2 px-2 py-1 text-xs font-mono font-bold"
            style={{ backgroundColor: labelColor, color: '#000' }}
          >
            {label}
          </div>
        )}
        
        {/* Slice info */}
        {totalSlices > 1 && (
          <div className="absolute bottom-2 right-2 bg-black/80 px-2 py-1 font-mono text-xs text-white">
            {currentSlice + 1} / {totalSlices}
          </div>
        )}
      </div>
      
      {/* Controls */}
      {showControls && totalSlices > 1 && (
        <div className="p-3 border-t border-[#262626] bg-[#0a0a0a]">
          {/* Slider */}
          <div className="mb-3">
            <Slider
              data-testid={`slice-slider-${label?.toLowerCase() || 'default'}`}
              value={[currentSlice]}
              onValueChange={([v]) => onSliceChange(v)}
              max={totalSlices - 1}
              step={1}
              className="w-full"
            />
          </div>
          
          {/* Buttons */}
          <div className="flex items-center justify-center gap-2">
            <Button
              data-testid="first-slice-btn"
              variant="ghost"
              size="icon"
              className="h-8 w-8 text-gray-400 hover:text-white hover:bg-[#1a1a1a] rounded-none"
              onClick={handleFirstSlice}
            >
              <SkipBack size={16} weight="fill" />
            </Button>
            
            <Button
              data-testid="prev-slice-btn"
              variant="ghost"
              size="icon"
              className="h-8 w-8 text-gray-400 hover:text-white hover:bg-[#1a1a1a] rounded-none"
              onClick={handlePrevSlice}
            >
              <CaretLeft size={16} weight="fill" />
            </Button>
            
            <Button
              data-testid="play-pause-btn"
              variant="ghost"
              size="icon"
              className={`h-8 w-8 rounded-none ${isPlaying ? 'text-[#F5D000]' : 'text-gray-400 hover:text-white'} hover:bg-[#1a1a1a]`}
              onClick={() => setIsPlaying(!isPlaying)}
            >
              {isPlaying ? <Pause size={16} weight="fill" /> : <Play size={16} weight="fill" />}
            </Button>
            
            <Button
              data-testid="next-slice-btn"
              variant="ghost"
              size="icon"
              className="h-8 w-8 text-gray-400 hover:text-white hover:bg-[#1a1a1a] rounded-none"
              onClick={handleNextSlice}
            >
              <CaretRight size={16} weight="fill" />
            </Button>
            
            <Button
              data-testid="last-slice-btn"
              variant="ghost"
              size="icon"
              className="h-8 w-8 text-gray-400 hover:text-white hover:bg-[#1a1a1a] rounded-none"
              onClick={handleLastSlice}
            >
              <SkipForward size={16} weight="fill" />
            </Button>
          </div>
          
          {/* Keyboard hint */}
          <div className="mt-2 text-center text-[10px] font-mono text-gray-600">
            ← → navegar | ESPAÇO reproduzir
          </div>
        </div>
      )}
    </div>
  );
}

export default SliceViewer;
