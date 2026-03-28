import React, { useState } from 'react';
import { toast } from 'sonner';
import axios from 'axios';
import {
  ChartLine,
  CircleNotch,
  Download,
  Info
} from '@phosphor-icons/react';
import { Button } from '@/components/ui/button';
import { Slider } from '@/components/ui/slider';
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from '@/components/ui/tooltip';

const API = `${process.env.REACT_APP_BACKEND_URL}/api`;

export default function ADCPanel({ jobId, hasGeneratedVolumes, onAdcCalculated }) {
  const [isCalculating, setIsCalculating] = useState(false);
  const [adcData, setAdcData] = useState(null);
  const [currentSlice, setCurrentSlice] = useState(0);

  const calculateADC = async () => {
    if (!jobId) {
      toast.error('Nenhum job ativo');
      return;
    }

    setIsCalculating(true);
    try {
      const response = await axios.post(`${API}/jobs/${jobId}/calculate-adc`, {
        job_id: jobId
      });
      
      setAdcData(response.data);
      setCurrentSlice(Math.floor(response.data.n_slices / 2));
      toast.success('Mapa ADC calculado!');
      
      if (onAdcCalculated) {
        onAdcCalculated(response.data);
      }
    } catch (error) {
      const msg = error.response?.data?.detail || 'Erro ao calcular ADC';
      toast.error(msg);
    } finally {
      setIsCalculating(false);
    }
  };

  const fetchSlice = async (sliceIndex) => {
    if (!jobId) return;
    
    try {
      const response = await axios.get(`${API}/jobs/${jobId}/adc-slice/${sliceIndex}`);
      setAdcData(prev => ({
        ...prev,
        preview: response.data.preview
      }));
      setCurrentSlice(sliceIndex);
    } catch (error) {
      console.error('Failed to fetch ADC slice:', error);
    }
  };

  const formatAdcValue = (value) => {
    if (!value) return '-';
    return (value * 1e6).toFixed(1) + ' ×10⁻⁶';
  };

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-2">
        <ChartLine size={16} className="text-[#00E5FF]" />
        <h4 className="text-xs font-mono text-[#00E5FF] uppercase tracking-wider">
          Mapa ADC
        </h4>
        <Tooltip>
          <TooltipTrigger>
            <Info size={12} className="text-gray-500" />
          </TooltipTrigger>
          <TooltipContent className="bg-[#111111] border-[#262626] rounded-none max-w-xs">
            <p className="text-xs">
              ADC (Coeficiente de Difusão Aparente) quantifica a mobilidade 
              molecular da água. Calculado usando regressão linear em múltiplos b-values.
            </p>
          </TooltipContent>
        </Tooltip>
      </div>

      {!adcData ? (
        <Button
          data-testid="calculate-adc-btn"
          onClick={calculateADC}
          disabled={isCalculating || !hasGeneratedVolumes}
          className="w-full btn-secondary text-xs"
        >
          {isCalculating ? (
            <>
              <CircleNotch size={14} className="animate-spin mr-2" />
              CALCULANDO...
            </>
          ) : (
            <>
              <ChartLine size={14} className="mr-2" />
              CALCULAR ADC
            </>
          )}
        </Button>
      ) : (
        <div className="space-y-3">
          {/* ADC Preview */}
          <div className="relative bg-black border border-[#262626]">
            <img
              src={`data:image/png;base64,${adcData.preview}`}
              alt="ADC Map"
              className="w-full h-40 object-contain"
              style={{ imageRendering: 'pixelated' }}
            />
            <div className="absolute top-1 left-1 bg-[#00E5FF] text-black text-[10px] font-mono px-1 font-bold">
              ADC
            </div>
            <div className="absolute bottom-1 right-1 bg-black/80 text-white text-[10px] font-mono px-1">
              {currentSlice + 1}/{adcData.n_slices}
            </div>
          </div>

          {/* Slice Navigation */}
          {adcData.n_slices > 1 && (
            <div className="flex items-center gap-2">
              <span className="text-[10px] font-mono text-gray-500">SLICE</span>
              <Slider
                data-testid="adc-slice-slider"
                value={[currentSlice]}
                onValueChange={([v]) => fetchSlice(v)}
                max={adcData.n_slices - 1}
                step={1}
                className="flex-1"
              />
            </div>
          )}

          {/* Statistics */}
          {adcData.report && (
            <div className="p-3 border border-[#262626] bg-[#0a0a0a] space-y-2">
              <h5 className="text-[10px] font-mono text-gray-500 uppercase">
                Estatísticas Globais
              </h5>
              <div className="grid grid-cols-2 gap-2 text-xs font-mono">
                <div>
                  <span className="text-gray-500">Média:</span>
                  <span className="text-[#00E5FF] ml-1">
                    {formatAdcValue(adcData.report.global_stats?.mean)}
                  </span>
                </div>
                <div>
                  <span className="text-gray-500">Mediana:</span>
                  <span className="text-white ml-1">
                    {formatAdcValue(adcData.report.global_stats?.median)}
                  </span>
                </div>
                <div>
                  <span className="text-gray-500">Min:</span>
                  <span className="text-white ml-1">
                    {formatAdcValue(adcData.report.global_stats?.min)}
                  </span>
                </div>
                <div>
                  <span className="text-gray-500">Max:</span>
                  <span className="text-white ml-1">
                    {formatAdcValue(adcData.report.global_stats?.max)}
                  </span>
                </div>
              </div>

              {/* Tissue Distribution */}
              {adcData.report.tissue_distribution && (
                <div className="mt-2 pt-2 border-t border-[#262626]">
                  <h5 className="text-[10px] font-mono text-gray-500 uppercase mb-1">
                    Distribuição Tecidual
                  </h5>
                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-[10px]">
                      <span className="text-red-400">Restrito:</span>
                      <span className="font-mono">
                        {adcData.report.tissue_distribution.restricted_diffusion_percent}%
                      </span>
                    </div>
                    <div className="flex items-center justify-between text-[10px]">
                      <span className="text-green-400">Normal:</span>
                      <span className="font-mono">
                        {adcData.report.tissue_distribution.normal_percent}%
                      </span>
                    </div>
                    <div className="flex items-center justify-between text-[10px]">
                      <span className="text-blue-400">Elevado:</span>
                      <span className="font-mono">
                        {adcData.report.tissue_distribution.elevated_percent}%
                      </span>
                    </div>
                  </div>
                </div>
              )}

              {/* Interpretation */}
              {adcData.report.interpretation && (
                <div className="mt-2 pt-2 border-t border-[#262626]">
                  <p className="text-[10px] text-gray-400 italic">
                    {adcData.report.interpretation}
                  </p>
                </div>
              )}
            </div>
          )}

          {/* Recalculate */}
          <Button
            variant="ghost"
            onClick={calculateADC}
            disabled={isCalculating}
            className="w-full text-[10px] text-gray-500 hover:text-white"
          >
            Recalcular ADC
          </Button>
        </div>
      )}

      {/* Unit info */}
      <p className="text-[9px] font-mono text-gray-600 text-center">
        Unidade: mm²/s (×10⁻⁶ exibido)
      </p>
    </div>
  );
}
