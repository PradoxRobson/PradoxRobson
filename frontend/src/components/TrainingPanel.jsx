import React, { useState, useEffect } from 'react';
import { toast } from 'sonner';
import axios from 'axios';
import {
  Brain,
  Play,
  CircleNotch,
  CheckCircle,
  Warning,
  ChartLine,
  Upload
} from '@phosphor-icons/react';
import { Button } from '@/components/ui/button';
import { Progress } from '@/components/ui/progress';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';

const API = `${process.env.REACT_APP_BACKEND_URL}/api`;

export default function TrainingPanel({ onTrainingComplete }) {
  const [trainingJobId, setTrainingJobId] = useState(null);
  const [trainingStatus, setTrainingStatus] = useState(null);
  const [selectedModel, setSelectedModel] = useState('cgan-v1');
  const [epochs, setEpochs] = useState(50);
  const [batchSize, setBatchSize] = useState(4);
  const [isUploading, setIsUploading] = useState(false);
  const [dataUploaded, setDataUploaded] = useState(false);
  const [isTraining, setIsTraining] = useState(false);

  // Poll training status
  useEffect(() => {
    let interval;
    if (trainingJobId && isTraining) {
      interval = setInterval(async () => {
        try {
          const response = await axios.get(`${API}/training/${trainingJobId}`);
          setTrainingStatus(response.data);
          
          if (response.data.status === 'completed') {
            setIsTraining(false);
            toast.success('Treinamento concluído! Pesos salvos.');
            if (onTrainingComplete) onTrainingComplete();
          } else if (response.data.status === 'failed') {
            setIsTraining(false);
            toast.error(`Treinamento falhou: ${response.data.error_message}`);
          }
        } catch (error) {
          console.error('Failed to fetch training status:', error);
        }
      }, 2000);
    }
    return () => clearInterval(interval);
  }, [trainingJobId, isTraining, onTrainingComplete]);

  const createTrainingJob = async () => {
    try {
      const response = await axios.post(`${API}/training/create`, {
        model_id: selectedModel,
        epochs: epochs,
        batch_size: batchSize
      });
      setTrainingJobId(response.data.job_id);
      toast.success('Job de treinamento criado');
      return response.data.job_id;
    } catch (error) {
      toast.error('Falha ao criar job de treinamento');
      throw error;
    }
  };

  const handleDataUpload = async (e) => {
    e.preventDefault();
    
    let jobId = trainingJobId;
    if (!jobId) {
      jobId = await createTrainingJob();
    }

    const t1File = document.getElementById('t1-train').files[0];
    const t2File = document.getElementById('t2-train').files[0];
    const dwiFile = document.getElementById('dwi-train').files[0];

    if (!t1File || !t2File || !dwiFile) {
      toast.error('Selecione todos os arquivos');
      return;
    }

    setIsUploading(true);
    const formData = new FormData();
    formData.append('t1_file', t1File);
    formData.append('t2_file', t2File);
    formData.append('dwi_file', dwiFile);

    try {
      const response = await axios.post(
        `${API}/training/${jobId}/upload-data`,
        formData,
        { headers: { 'Content-Type': 'multipart/form-data' } }
      );
      
      setDataUploaded(true);
      toast.success(`Dados carregados: ${response.data.dwi_b_values.length} b-values`);
    } catch (error) {
      const msg = error.response?.data?.detail || 'Falha no upload';
      toast.error(msg);
    } finally {
      setIsUploading(false);
    }
  };

  const startTraining = async () => {
    if (!trainingJobId || !dataUploaded) {
      toast.error('Carregue os dados primeiro');
      return;
    }

    try {
      setIsTraining(true);
      await axios.post(`${API}/training/${trainingJobId}/start`);
      toast.info('Treinamento iniciado...');
    } catch (error) {
      setIsTraining(false);
      const msg = error.response?.data?.detail || 'Falha ao iniciar';
      toast.error(msg);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-2 mb-4">
        <Brain size={20} className="text-[#F5D000]" />
        <h3 className="text-sm font-bold text-white uppercase tracking-wider">
          Treinamento de Modelo
        </h3>
      </div>

      {/* Model Selection */}
      <div className="space-y-3">
        <Label className="text-xs font-mono text-gray-500">MODELO</Label>
        <Select value={selectedModel} onValueChange={setSelectedModel} disabled={isTraining}>
          <SelectTrigger className="bg-transparent border-[#262626] text-white font-mono text-sm rounded-none">
            <SelectValue />
          </SelectTrigger>
          <SelectContent className="bg-[#111111] border-[#262626] rounded-none">
            <SelectItem value="cgan-v1" className="text-white font-mono text-sm">
              Conditional GAN (U-Net)
            </SelectItem>
            <SelectItem value="cyclegan-v2" className="text-white font-mono text-sm">
              CycleGAN (ResNet)
            </SelectItem>
          </SelectContent>
        </Select>
      </div>

      {/* Training Parameters */}
      <div className="grid grid-cols-2 gap-3">
        <div>
          <Label className="text-xs font-mono text-gray-500">EPOCHS</Label>
          <Input
            type="number"
            value={epochs}
            onChange={(e) => setEpochs(parseInt(e.target.value))}
            min={1}
            max={500}
            disabled={isTraining}
            className="bg-transparent border-[#262626] text-white font-mono rounded-none"
          />
        </div>
        <div>
          <Label className="text-xs font-mono text-gray-500">BATCH</Label>
          <Input
            type="number"
            value={batchSize}
            onChange={(e) => setBatchSize(parseInt(e.target.value))}
            min={1}
            max={32}
            disabled={isTraining}
            className="bg-transparent border-[#262626] text-white font-mono rounded-none"
          />
        </div>
      </div>

      {/* Data Upload */}
      <form onSubmit={handleDataUpload} className="space-y-3">
        <Label className="text-xs font-mono text-gray-500">DADOS PAREADOS</Label>
        
        <div className="space-y-2">
          <div className="flex items-center gap-2">
            <Input
              id="t1-train"
              type="file"
              accept=".npy,.npz,.zip"
              disabled={isTraining || dataUploaded}
              className="bg-transparent border-[#262626] text-white text-xs rounded-none"
            />
            <span className="text-xs text-gray-500 w-8">T1</span>
          </div>
          
          <div className="flex items-center gap-2">
            <Input
              id="t2-train"
              type="file"
              accept=".npy,.npz,.zip"
              disabled={isTraining || dataUploaded}
              className="bg-transparent border-[#262626] text-white text-xs rounded-none"
            />
            <span className="text-xs text-gray-500 w-8">T2</span>
          </div>
          
          <div className="flex items-center gap-2">
            <Input
              id="dwi-train"
              type="file"
              accept=".npy,.npz,.zip"
              disabled={isTraining || dataUploaded}
              className="bg-transparent border-[#262626] text-white text-xs rounded-none"
            />
            <span className="text-xs text-gray-500 w-8">DWI</span>
          </div>
        </div>

        {!dataUploaded && (
          <Button
            type="submit"
            disabled={isUploading || isTraining}
            className="w-full btn-secondary text-xs"
          >
            {isUploading ? (
              <>
                <CircleNotch size={14} className="animate-spin mr-2" />
                CARREGANDO...
              </>
            ) : (
              <>
                <Upload size={14} className="mr-2" />
                CARREGAR DADOS
              </>
            )}
          </Button>
        )}
      </form>

      {/* Start Training Button */}
      {dataUploaded && !isTraining && (
        <Button
          onClick={startTraining}
          className="w-full btn-primary"
        >
          <Play size={16} weight="fill" className="mr-2" />
          INICIAR TREINAMENTO
        </Button>
      )}

      {/* Training Progress */}
      {trainingStatus && isTraining && (
        <div className="p-4 border border-[#262626] bg-[#0a0a0a] space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-mono text-gray-400">
              Epoch {trainingStatus.current_epoch || 0}/{epochs}
            </span>
            <CircleNotch size={16} className="text-[#00E5FF] animate-spin" />
          </div>
          
          <Progress value={trainingStatus.progress || 0} className="h-2 bg-[#262626]" />
          
          {trainingStatus.losses && (
            <div className="grid grid-cols-2 gap-2 text-xs font-mono">
              <div>
                <span className="text-gray-500">G Loss:</span>
                <span className="text-[#F5D000] ml-2">
                  {trainingStatus.losses.g_loss?.toFixed(4) || '-'}
                </span>
              </div>
              <div>
                <span className="text-gray-500">D Loss:</span>
                <span className="text-[#00E5FF] ml-2">
                  {trainingStatus.losses.d_loss?.toFixed(4) || '-'}
                </span>
              </div>
              <div>
                <span className="text-gray-500">L1:</span>
                <span className="text-white ml-2">
                  {trainingStatus.losses.l1_loss?.toFixed(4) || '-'}
                </span>
              </div>
              <div>
                <span className="text-gray-500">SSIM:</span>
                <span className="text-white ml-2">
                  {trainingStatus.losses.ssim_loss?.toFixed(4) || '-'}
                </span>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Completed Status */}
      {trainingStatus?.status === 'completed' && (
        <div className="p-4 border border-green-500/30 bg-green-500/5 flex items-center gap-3">
          <CheckCircle size={20} className="text-green-500" />
          <div>
            <p className="text-sm text-white font-bold">Treinamento Concluído</p>
            <p className="text-xs text-gray-400">
              Pesos salvos em /weights/{selectedModel}_weights.pth
            </p>
          </div>
        </div>
      )}

      {/* Instructions */}
      <div className="p-3 border border-[#262626] bg-[#0a0a0a]">
        <p className="text-[10px] font-mono text-gray-500 leading-relaxed">
          <span className="text-[#F5D000]">Formato esperado:</span><br />
          • T1/T2: arquivo .npy com shape (N, H, W)<br />
          • DWI: arquivo .npz com keys "b_0", "b_400", etc.
        </p>
      </div>
    </div>
  );
}
