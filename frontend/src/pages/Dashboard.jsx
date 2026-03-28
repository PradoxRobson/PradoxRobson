import React, { useState, useEffect, useCallback } from 'react';
import { toast } from 'sonner';
import axios from 'axios';
import {
  Brain,
  Upload,
  Play,
  Download,
  Info,
  Sparkle,
  CircleNotch,
  CaretLeft,
  CaretRight,
  CheckCircle,
  Warning,
  X,
  Cube,
  Stack,
  GraduationCap,
  Export,
  ChartLine
} from '@phosphor-icons/react';
import { Button } from '@/components/ui/button';
import { Progress } from '@/components/ui/progress';
import { ScrollArea } from '@/components/ui/scroll-area';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Slider } from '@/components/ui/slider';
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from '@/components/ui/tooltip';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import SliceViewer from '@/components/SliceViewer';
import TrainingPanel from '@/components/TrainingPanel';
import ADCPanel from '@/components/ADCPanel';

const API = `${process.env.REACT_APP_BACKEND_URL}/api`;

const B_VALUES = [0, 400, 800, 1000, 1400];

export default function Dashboard() {
  const [jobId, setJobId] = useState(null);
  const [jobStatus, setJobStatus] = useState(null);
  const [models, setModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState('cgan-v1');
  const [selectedBValues, setSelectedBValues] = useState([...B_VALUES]);
  const [t1Preview, setT1Preview] = useState(null);
  const [t2Preview, setT2Preview] = useState(null);
  const [t1Metadata, setT1Metadata] = useState(null);
  const [t2Metadata, setT2Metadata] = useState(null);
  const [t1Slices, setT1Slices] = useState(1);
  const [t2Slices, setT2Slices] = useState(1);
  const [currentSlice, setCurrentSlice] = useState(0);
  const [generatedImages, setGeneratedImages] = useState({});
  const [generatedVolumes, setGeneratedVolumes] = useState({});
  const [activeBValue, setActiveBValue] = useState(0);
  const [isProcessing, setIsProcessing] = useState(false);
  const [activeTab, setActiveTab] = useState('synthesis'); // 'synthesis' or 'training'
  const [isExporting, setIsExporting] = useState(false);
  const [progress, setProgress] = useState(0);
  const [aiExplanation, setAiExplanation] = useState('');
  const [isLoadingAI, setIsLoadingAI] = useState(false);
  const [showComparison, setShowComparison] = useState(false);
  const [comparisonPosition, setComparisonPosition] = useState(50);
  const [viewMode, setViewMode] = useState('single'); // 'single' or '3d'

  // Fetch available models
  useEffect(() => {
    const fetchModels = async () => {
      try {
        const response = await axios.get(`${API}/models`);
        setModels(response.data);
      } catch (error) {
        console.error('Failed to fetch models:', error);
      }
    };
    fetchModels();
  }, []);

  // Poll job status when processing
  useEffect(() => {
    let interval;
    if (jobId && isProcessing) {
      interval = setInterval(async () => {
        try {
          const response = await axios.get(`${API}/jobs/${jobId}`);
          const job = response.data;
          setJobStatus(job);
          setProgress(job.progress || 0);
          
          if (job.t1_preview) setT1Preview(job.t1_preview);
          if (job.t2_preview) setT2Preview(job.t2_preview);
          if (job.t1_slices) setT1Slices(job.t1_slices);
          if (job.t2_slices) setT2Slices(job.t2_slices);
          if (job.generated_images) {
            setGeneratedImages(job.generated_images);
          }
          if (job.generated_volumes) {
            setGeneratedVolumes(job.generated_volumes);
          }
          
          if (job.status === 'completed') {
            setIsProcessing(false);
            toast.success('Síntese DWI 3D concluída!');
          } else if (job.status === 'failed') {
            setIsProcessing(false);
            toast.error(`Erro: ${job.error_message || 'Falha desconhecida'}`);
          }
        } catch (error) {
          console.error('Failed to fetch job status:', error);
        }
      }, 1000);
    }
    return () => clearInterval(interval);
  }, [jobId, isProcessing]);

  const createJob = async () => {
    try {
      const response = await axios.post(`${API}/jobs/create`);
      setJobId(response.data.job_id);
      setJobStatus({ status: 'pending' });
      setGeneratedImages({});
      setGeneratedVolumes({});
      setT1Preview(null);
      setT2Preview(null);
      setT1Slices(1);
      setT2Slices(1);
      setCurrentSlice(0);
      setProgress(0);
      return response.data.job_id;
    } catch (error) {
      toast.error('Falha ao criar job');
      throw error;
    }
  };

  const handleFileUpload = async (file, type) => {
    let currentJobId = jobId;
    if (!currentJobId) {
      currentJobId = await createJob();
    }

    const formData = new FormData();
    formData.append('file', file);

    try {
      const isZip = file.name.toLowerCase().endsWith('.zip');
      const response = await axios.post(`${API}/jobs/${currentJobId}/upload-${type}`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      
      // Handle response
      if (response.data.preview) {
        if (type === 't1') {
          setT1Preview(response.data.preview);
          setT1Metadata(response.data.metadata);
          setT1Slices(response.data.num_slices || 1);
        } else {
          setT2Preview(response.data.preview);
          setT2Metadata(response.data.metadata);
          setT2Slices(response.data.num_slices || 1);
        }
        
        const numSlices = response.data.num_slices || 1;
        if (numSlices > 1) {
          toast.success(`Série DICOM ${type.toUpperCase()} carregada: ${numSlices} slices`);
          setViewMode('3d');
        } else {
          toast.success(`DICOM ${type.toUpperCase()} carregado`);
        }
      } else {
        // Refresh job status to get preview for non-DICOM files
        const jobResponse = await axios.get(`${API}/jobs/${currentJobId}`);
        if (jobResponse.data.t1_preview) setT1Preview(jobResponse.data.t1_preview);
        if (jobResponse.data.t2_preview) setT2Preview(jobResponse.data.t2_preview);
        toast.success(`Imagem ${type.toUpperCase()} carregada`);
      }
    } catch (error) {
      const errorMsg = error.response?.data?.detail || `Falha ao carregar ${type.toUpperCase()}`;
      toast.error(errorMsg);
    }
  };

  const handleDemoImages = async () => {
    let currentJobId = jobId;
    if (!currentJobId) {
      currentJobId = await createJob();
    }

    try {
      // Generate 3D demo volume with 10 slices
      const response = await axios.post(`${API}/jobs/${currentJobId}/upload-demo?num_slices=10`);
      setT1Preview(response.data.t1_preview);
      setT2Preview(response.data.t2_preview);
      setT1Slices(response.data.num_slices || 1);
      setT2Slices(response.data.num_slices || 1);
      setCurrentSlice(response.data.current_slice || 0);
      setViewMode('3d');
      toast.success(`Volume 3D demo gerado: ${response.data.num_slices} slices`);
    } catch (error) {
      toast.error('Falha ao gerar volume demo');
    }
  };

  const fetchSlice = async (modality, sliceIndex) => {
    if (!jobId) return null;
    try {
      const response = await axios.get(`${API}/jobs/${jobId}/slice/${modality}/${sliceIndex}`);
      return response.data.preview;
    } catch (error) {
      console.error(`Failed to fetch ${modality} slice ${sliceIndex}:`, error);
      return null;
    }
  };

  const handleSliceChange = async (newSlice) => {
    setCurrentSlice(newSlice);
    
    // Fetch new slice previews
    const [t1Slice, t2Slice] = await Promise.all([
      fetchSlice('t1', newSlice),
      fetchSlice('t2', newSlice)
    ]);
    
    if (t1Slice) setT1Preview(t1Slice);
    if (t2Slice) setT2Preview(t2Slice);
  };

  const startSynthesis = async () => {
    if (!jobId || !t1Preview || !t2Preview) {
      toast.error('Carregue imagens T1 e T2 primeiro');
      return;
    }

    if (selectedBValues.length === 0) {
      toast.error('Selecione pelo menos um b-value');
      return;
    }

    try {
      setIsProcessing(true);
      setProgress(0);
      const numSlices = Math.max(t1Slices, t2Slices);
      await axios.post(`${API}/jobs/${jobId}/synthesize`, {
        job_id: jobId,
        b_values: selectedBValues,
        model_id: selectedModel
      });
      toast.info(`Processamento 3D iniciado: ${numSlices} slices x ${selectedBValues.length} b-values`);
    } catch (error) {
      setIsProcessing(false);
      toast.error('Falha ao iniciar síntese');
    }
  };

  const toggleBValue = (bValue) => {
    setSelectedBValues(prev => 
      prev.includes(bValue) 
        ? prev.filter(v => v !== bValue)
        : [...prev, bValue].sort((a, b) => a - b)
    );
  };

  const getAIExplanation = async () => {
    if (!jobId) return;
    
    setIsLoadingAI(true);
    try {
      const response = await axios.post(`${API}/ai/explain`, {
        job_id: jobId
      });
      setAiExplanation(response.data.explanation);
    } catch (error) {
      toast.error('Falha ao obter explicação AI');
    } finally {
      setIsLoadingAI(false);
    }
  };

  const downloadImage = (bValue) => {
    const imageData = generatedImages[bValue];
    if (!imageData) return;

    const link = document.createElement('a');
    link.href = `data:image/png;base64,${imageData}`;
    link.download = `dwi_b${bValue}_slice${currentSlice}.png`;
    link.click();
  };

  const getCurrentDWISlice = () => {
    // Get current slice from generated volumes
    const volume = generatedVolumes[activeBValue];
    if (volume && volume[currentSlice]) {
      return volume[currentSlice];
    }
    // Fall back to single image
    return generatedImages[activeBValue];
  };

  const exportDicom = async (includeAdc = false) => {
    if (!jobId || Object.keys(generatedVolumes).length === 0) {
      toast.error('Nenhum resultado para exportar');
      return;
    }

    setIsExporting(true);
    try {
      const response = await axios.post(
        `${API}/jobs/${jobId}/export-dicom`,
        {
          job_id: jobId,
          include_adc: includeAdc,
          patient_name: 'DWI_Synthetic'
        },
        { responseType: 'blob' }
      );

      // Download the ZIP file
      const url = window.URL.createObjectURL(new Blob([response.data]));
      const link = document.createElement('a');
      link.href = url;
      link.download = `dwi_dicom_${jobId.slice(0, 8)}.zip`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      window.URL.revokeObjectURL(url);
      
      toast.success('DICOM exportado com sucesso!');
    } catch (error) {
      toast.error('Falha ao exportar DICOM');
    } finally {
      setIsExporting(false);
    }
  };

  const handleDrop = useCallback((e, type) => {
    e.preventDefault();
    const file = e.dataTransfer.files[0];
    if (file) {
      handleFileUpload(file, type);
    }
  }, [jobId]);

  return (
    <TooltipProvider>
      <div className="min-h-screen bg-[#050505]">
        {/* Header */}
        <header className="app-header h-16 flex items-center justify-between px-6">
          <div className="flex items-center gap-4">
            <Brain size={32} weight="bold" className="text-[#F5D000]" />
            <div>
              <h1 className="text-lg font-bold tracking-tight text-white font-['Chivo']">
                DWI SYNTHESIS
              </h1>
              <p className="text-xs font-mono text-gray-500 tracking-wider">
                T1/T2 → DIFFUSION WEIGHTED IMAGING
              </p>
            </div>
          </div>

          {/* Mode Tabs */}
          <div className="flex items-center">
            <button
              data-testid="synthesis-tab"
              className={`px-4 py-2 text-xs font-mono uppercase tracking-wider border-b-2 transition-colors ${
                activeTab === 'synthesis' 
                  ? 'border-[#F5D000] text-[#F5D000]' 
                  : 'border-transparent text-gray-500 hover:text-white'
              }`}
              onClick={() => setActiveTab('synthesis')}
            >
              Síntese
            </button>
            <button
              data-testid="training-tab"
              className={`px-4 py-2 text-xs font-mono uppercase tracking-wider border-b-2 transition-colors ${
                activeTab === 'training' 
                  ? 'border-[#F5D000] text-[#F5D000]' 
                  : 'border-transparent text-gray-500 hover:text-white'
              }`}
              onClick={() => setActiveTab('training')}
            >
              <GraduationCap size={14} className="inline mr-1" />
              Treinamento
            </button>
          </div>
          
          <div className="flex items-center gap-4">
            <Select value={selectedModel} onValueChange={setSelectedModel}>
              <SelectTrigger 
                data-testid="model-selector" 
                className="w-[200px] bg-transparent border-[#262626] text-white font-mono text-sm rounded-none"
              >
                <SelectValue placeholder="Selecionar modelo" />
              </SelectTrigger>
              <SelectContent className="bg-[#111111] border-[#262626] rounded-none">
                {models.map(model => (
                  <SelectItem 
                    key={model.id} 
                    value={model.id}
                    className="text-white font-mono text-sm focus:bg-[#262626] focus:text-white rounded-none"
                  >
                    {model.name} {model.weights_available && '✓'}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            
            {/* Export DICOM Button */}
            {Object.keys(generatedVolumes).length > 0 && (
              <Button
                data-testid="export-dicom-btn"
                variant="outline"
                onClick={() => exportDicom(true)}
                disabled={isExporting}
                className="btn-secondary text-xs"
              >
                {isExporting ? (
                  <CircleNotch size={14} className="animate-spin mr-2" />
                ) : (
                  <Export size={14} className="mr-2" />
                )}
                DICOM
              </Button>
            )}
            
            <Tooltip>
              <TooltipTrigger asChild>
                <Button 
                  data-testid="info-button"
                  variant="ghost" 
                  size="icon"
                  className="text-gray-400 hover:text-white hover:bg-[#1a1a1a] rounded-none"
                >
                  <Info size={20} />
                </Button>
              </TooltipTrigger>
              <TooltipContent className="bg-[#111111] border-[#262626] rounded-none p-4 max-w-xs">
                <p className="text-sm text-gray-300">
                  Gera imagens DWI sintéticas a partir de T1/T2 usando redes adversariais condicionais (GANs).
                </p>
              </TooltipContent>
            </Tooltip>
          </div>
        </header>

        {/* Progress bar */}
        {isProcessing && (
          <div className="h-1 bg-[#111111] relative overflow-hidden">
            <div 
              className="progress-bar absolute left-0 top-0 h-full"
              style={{ width: `${progress}%` }}
            />
          </div>
        )}

        {/* Training Mode */}
        {activeTab === 'training' && (
          <main className="p-8 max-w-2xl mx-auto">
            <TrainingPanel 
              onTrainingComplete={() => {
                // Refresh models to update weights_available status
                axios.get(`${API}/models`).then(res => setModels(res.data));
              }}
            />
          </main>
        )}

        {/* Synthesis Mode - Main Grid */}
        {activeTab === 'synthesis' && (
        <main className="main-grid">
          {/* Left Panel - Upload & Controls */}
          <aside className="left-panel bg-[#0a0a0a] p-4">
            <ScrollArea className="h-full">
              <div className="space-y-6">
                {/* Upload Section */}
                <section>
                  <h3 className="tech-label mb-3">ENTRADA (SÉRIE DICOM)</h3>
                  
                  {/* Instructions */}
                  <div className="mb-3 p-3 border border-[#262626] bg-[#111111]">
                    <p className="text-[10px] font-mono text-gray-400">
                      <span className="text-[#F5D000]">Formato:</span> ZIP contendo série DICOM<br/>
                      <span className="text-[#00E5FF]">Exemplo:</span> T1.zip com múltiplos arquivos .dcm
                    </p>
                  </div>
                  
                  {/* T1 Upload */}
                  <div 
                    data-testid="t1-upload-zone"
                    className={`dropzone mb-3 ${t1Preview ? 'border-green-500/50' : ''}`}
                    onDrop={(e) => handleDrop(e, 't1')}
                    onDragOver={(e) => e.preventDefault()}
                    onClick={() => document.getElementById('t1-input').click()}
                  >
                    <input 
                      id="t1-input"
                      type="file" 
                      className="hidden" 
                      accept=".zip,.dcm,.dicom"
                      onChange={(e) => e.target.files[0] && handleFileUpload(e.target.files[0], 't1')}
                    />
                    {t1Preview ? (
                      <div className="relative">
                        <img 
                          src={`data:image/png;base64,${t1Preview}`} 
                          alt="T1" 
                          className="w-full h-32 object-contain mri-image"
                        />
                        <span className="absolute top-1 left-1 bg-[#F5D000] text-black text-xs font-mono px-2 py-0.5">
                          T1
                        </span>
                        {t1Slices > 1 && (
                          <span className="absolute top-1 right-1 bg-[#F5D000] text-black text-[10px] font-mono px-1 flex items-center gap-1">
                            <Stack size={12} weight="bold" />
                            {t1Slices}
                          </span>
                        )}
                        {t1Metadata && (
                          <span className="absolute bottom-1 left-1 bg-black/80 text-[#00E5FF] text-[10px] font-mono px-1">
                            {t1Metadata.rows}x{t1Metadata.columns}
                          </span>
                        )}
                      </div>
                    ) : (
                      <div className="py-4">
                        <Upload size={24} className="mx-auto mb-2 text-gray-500" />
                        <p className="text-sm text-gray-400">T1 DICOM</p>
                        <p className="text-xs text-gray-600 mt-1">.dcm ou .zip (série)</p>
                      </div>
                    )}
                  </div>

                  {/* T2 Upload */}
                  <div 
                    data-testid="t2-upload-zone"
                    className={`dropzone mb-3 ${t2Preview ? 'border-green-500/50' : ''}`}
                    onDrop={(e) => handleDrop(e, 't2')}
                    onDragOver={(e) => e.preventDefault()}
                    onClick={() => document.getElementById('t2-input').click()}
                  >
                    <input 
                      id="t2-input"
                      type="file" 
                      className="hidden" 
                      accept=".zip,.dcm,.dicom"
                      onChange={(e) => e.target.files[0] && handleFileUpload(e.target.files[0], 't2')}
                    />
                    {t2Preview ? (
                      <div className="relative">
                        <img 
                          src={`data:image/png;base64,${t2Preview}`} 
                          alt="T2" 
                          className="w-full h-32 object-contain mri-image"
                        />
                        <span className="absolute top-1 left-1 bg-[#00E5FF] text-black text-xs font-mono px-2 py-0.5">
                          T2
                        </span>
                        {t2Slices > 1 && (
                          <span className="absolute top-1 right-1 bg-[#00E5FF] text-black text-[10px] font-mono px-1 flex items-center gap-1">
                            <Stack size={12} weight="bold" />
                            {t2Slices}
                          </span>
                        )}
                        {t2Metadata && (
                          <span className="absolute bottom-1 left-1 bg-black/80 text-[#00E5FF] text-[10px] font-mono px-1">
                            {t2Metadata.rows}x{t2Metadata.columns}
                          </span>
                        )}
                      </div>
                    ) : (
                      <div className="py-4">
                        <Upload size={24} className="mx-auto mb-2 text-gray-500" />
                        <p className="text-sm text-gray-400">T2 DICOM</p>
                        <p className="text-xs text-gray-600 mt-1">.dcm ou .zip (série)</p>
                      </div>
                    )}
                  </div>

                  {/* Volume Info */}
                  {(t1Slices > 1 || t2Slices > 1) && (
                    <div className="mb-3 p-3 border border-[#00E5FF]/30 bg-[#00E5FF]/5">
                      <div className="flex items-center gap-2 mb-2">
                        <Cube size={16} className="text-[#00E5FF]" />
                        <h4 className="text-xs font-mono text-[#00E5FF]">VOLUME 3D</h4>
                      </div>
                      <div className="text-xs font-mono text-gray-400 space-y-1">
                        {t1Slices > 1 && <p>T1: {t1Slices} slices</p>}
                        {t2Slices > 1 && <p>T2: {t2Slices} slices</p>}
                      </div>
                    </div>
                  )}

                  {/* DICOM Metadata Display */}
                  {(t1Metadata || t2Metadata) && (
                    <div className="mb-3 p-3 border border-[#262626] bg-[#111111]">
                      <h4 className="text-xs font-mono text-gray-500 mb-2">DICOM INFO</h4>
                      {t1Metadata && (
                        <div className="text-xs font-mono text-gray-400 mb-1">
                          <span className="text-[#F5D000]">T1:</span> {t1Metadata.series_description || 'N/A'} | {t1Metadata.rows}x{t1Metadata.columns}
                        </div>
                      )}
                      {t2Metadata && (
                        <div className="text-xs font-mono text-gray-400">
                          <span className="text-[#00E5FF]">T2:</span> {t2Metadata.series_description || 'N/A'} | {t2Metadata.rows}x{t2Metadata.columns}
                        </div>
                      )}
                    </div>
                  )}

                  <Button 
                    data-testid="demo-images-btn"
                    variant="outline" 
                    className="w-full btn-secondary text-xs"
                    onClick={handleDemoImages}
                  >
                    USAR IMAGENS DEMO
                  </Button>
                </section>

                {/* B-Value Selection */}
                <section>
                  <h3 className="tech-label mb-3">B-VALUES</h3>
                  <div className="space-y-2">
                    {B_VALUES.map(bValue => (
                      <label 
                        key={bValue}
                        className="flex items-center gap-3 p-3 border border-[#262626] cursor-pointer hover:border-[#F5D000] transition-colors"
                      >
                        <input 
                          type="checkbox"
                          data-testid={`b-value-${bValue}`}
                          checked={selectedBValues.includes(bValue)}
                          onChange={() => toggleBValue(bValue)}
                          className="accent-[#F5D000] w-4 h-4"
                        />
                        <span className="font-mono text-sm text-white">
                          B{bValue}
                        </span>
                        <span className="text-xs text-gray-500 ml-auto">
                          {bValue === 0 ? 'Baseline' : `${bValue} s/mm²`}
                        </span>
                      </label>
                    ))}
                  </div>
                </section>

                {/* Generate Button */}
                <Button 
                  data-testid="start-synthesis-btn"
                  className="w-full btn-primary"
                  onClick={startSynthesis}
                  disabled={isProcessing || !t1Preview || !t2Preview}
                >
                  {isProcessing ? (
                    <>
                      <CircleNotch size={20} className="animate-spin mr-2" />
                      PROCESSANDO {progress}%
                    </>
                  ) : (
                    <>
                      <Play size={20} weight="fill" className="mr-2" />
                      INICIAR SÍNTESE
                    </>
                  )}
                </Button>

                {/* Status */}
                {jobStatus && (
                  <div className="p-3 border border-[#262626] bg-[#111111]">
                    <div className="flex items-center gap-2 mb-2">
                      {jobStatus.status === 'completed' && (
                        <CheckCircle size={16} className="text-green-500" />
                      )}
                      {jobStatus.status === 'processing' && (
                        <CircleNotch size={16} className="text-[#00E5FF] animate-spin" />
                      )}
                      {jobStatus.status === 'failed' && (
                        <Warning size={16} className="text-red-500" />
                      )}
                      <span className="font-mono text-xs text-gray-400 uppercase">
                        {jobStatus.status}
                      </span>
                    </div>
                    {isProcessing && (
                      <Progress value={progress} className="h-1 bg-[#262626]" />
                    )}
                  </div>
                )}
              </div>
            </ScrollArea>
          </aside>

          {/* Center - Image Viewer */}
          <section className="bg-black relative flex flex-col">
            {/* B-Value Tabs */}
            {Object.keys(generatedImages).length > 0 && (
              <div className="b-value-selector border-b border-[#262626]">
                {selectedBValues.map(bValue => (
                  <button
                    key={bValue}
                    data-testid={`view-b${bValue}`}
                    className={`b-value-item ${activeBValue === bValue ? 'active' : ''}`}
                    onClick={() => setActiveBValue(bValue)}
                  >
                    B{bValue}
                  </button>
                ))}
              </div>
            )}

            {/* Image Display */}
            <div className="flex-1 image-viewer p-4">
              {getCurrentDWISlice() ? (
                <div className="relative w-full h-full flex items-center justify-center">
                  {showComparison && t2Preview ? (
                    <div className="image-compare-container">
                      <img 
                        src={`data:image/png;base64,${t2Preview}`}
                        alt="T2 Original"
                        className="absolute inset-0 w-full h-full object-contain mri-image"
                      />
                      <div 
                        className="absolute inset-0 overflow-hidden"
                        style={{ width: `${comparisonPosition}%` }}
                      >
                        <img 
                          src={`data:image/png;base64,${getCurrentDWISlice()}`}
                          alt={`DWI B${activeBValue}`}
                          className="w-full h-full object-contain mri-image"
                          style={{ width: `${100 / (comparisonPosition / 100)}%` }}
                        />
                      </div>
                      <div 
                        className="image-compare-slider"
                        style={{ left: `${comparisonPosition}%` }}
                      >
                        <div className="image-compare-handle">
                          <CaretLeft size={14} className="text-black" />
                          <CaretRight size={14} className="text-black" />
                        </div>
                      </div>
                      <input
                        type="range"
                        min="0"
                        max="100"
                        value={comparisonPosition}
                        onChange={(e) => setComparisonPosition(Number(e.target.value))}
                        className="absolute inset-0 w-full h-full opacity-0 cursor-ew-resize"
                      />
                      <div className="absolute bottom-4 left-4 bg-black/80 px-2 py-1">
                        <span className="font-mono text-xs text-[#00E5FF]">T2 ORIGINAL</span>
                      </div>
                      <div className="absolute bottom-4 right-4 bg-black/80 px-2 py-1">
                        <span className="font-mono text-xs text-[#F5D000]">DWI B{activeBValue}</span>
                      </div>
                    </div>
                  ) : (
                    <div className="text-center w-full">
                      <img 
                        src={`data:image/png;base64,${getCurrentDWISlice()}`}
                        alt={`DWI B${activeBValue}`}
                        className="max-w-full max-h-[50vh] object-contain mri-image mx-auto"
                      />
                      <div className="mt-4 flex items-center justify-center gap-4">
                        <span className="font-mono text-lg text-[#F5D000]">
                          DWI B{activeBValue}
                        </span>
                        <span className="text-xs text-gray-500">
                          {activeBValue === 0 ? 'Baseline (sem difusão)' : `${activeBValue} s/mm²`}
                        </span>
                        {(generatedVolumes[activeBValue]?.length > 1) && (
                          <span className="text-xs text-[#00E5FF] font-mono">
                            Slice {currentSlice + 1}/{generatedVolumes[activeBValue].length}
                          </span>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              ) : (
                <div className="flex flex-col items-center justify-center h-full text-center">
                  <Brain size={64} weight="thin" className="text-gray-700 mb-4" />
                  <p className="text-gray-500 font-mono text-sm">
                    {t1Preview && t2Preview 
                      ? 'Pronto para síntese. Clique em "Iniciar Síntese".'
                      : 'Carregue imagens T1 e T2 para começar.'}
                  </p>
                </div>
              )}
            </div>

            {/* Slice Navigation */}
            {(Object.keys(generatedVolumes).length > 0 && generatedVolumes[activeBValue]?.length > 1) && (
              <div className="px-4 py-3 border-t border-[#262626] bg-[#0a0a0a]">
                <div className="flex items-center gap-4">
                  <span className="text-xs font-mono text-gray-500 w-16">SLICE</span>
                  <Slider
                    data-testid="dwi-slice-slider"
                    value={[currentSlice]}
                    onValueChange={([v]) => setCurrentSlice(v)}
                    max={(generatedVolumes[activeBValue]?.length || 1) - 1}
                    step={1}
                    className="flex-1"
                  />
                  <span className="text-xs font-mono text-[#00E5FF] w-20 text-right">
                    {currentSlice + 1} / {generatedVolumes[activeBValue]?.length}
                  </span>
                </div>
              </div>
            )}

            {/* Bottom Controls */}
            {Object.keys(generatedImages).length > 0 && (
              <div className="p-4 border-t border-[#262626] flex items-center justify-between">
                <Button
                  data-testid="toggle-comparison"
                  variant="outline"
                  className="btn-secondary text-xs"
                  onClick={() => setShowComparison(!showComparison)}
                >
                  {showComparison ? 'VISTA SIMPLES' : 'COMPARAR COM T2'}
                </Button>
                
                <Button
                  data-testid="download-current"
                  variant="outline"
                  className="btn-secondary text-xs"
                  onClick={() => downloadImage(activeBValue)}
                >
                  <Download size={16} className="mr-2" />
                  DOWNLOAD B{activeBValue}
                </Button>
              </div>
            )}
          </section>

          {/* Right Panel - AI Explanation */}
          <aside className="right-panel bg-[#0a0a0a] p-4">
            <ScrollArea className="h-full">
              <div className="space-y-6">
                <section>
                  <div className="flex items-center justify-between mb-3">
                    <h3 className="tech-label">AI INSIGHTS</h3>
                    <Sparkle size={16} className="text-[#00E5FF]" />
                  </div>
                  
                  <Button
                    data-testid="get-ai-explanation"
                    variant="outline"
                    className="w-full btn-secondary text-xs mb-4"
                    onClick={getAIExplanation}
                    disabled={isLoadingAI || !jobId}
                  >
                    {isLoadingAI ? (
                      <>
                        <CircleNotch size={16} className="animate-spin mr-2" />
                        ANALISANDO...
                      </>
                    ) : (
                      <>
                        <Sparkle size={16} className="mr-2" />
                        EXPLICAR RESULTADOS
                      </>
                    )}
                  </Button>

                  {aiExplanation && (
                    <div className="p-4 border border-[#262626] bg-[#111111]">
                      <p className="terminal-text whitespace-pre-wrap">
                        {aiExplanation}
                      </p>
                    </div>
                  )}
                </section>

                {/* ADC Panel */}
                {Object.keys(generatedVolumes).length > 0 && (
                  <section>
                    <ADCPanel 
                      jobId={jobId}
                      hasGeneratedVolumes={Object.keys(generatedVolumes).length > 0}
                    />
                  </section>
                )}

                {/* Model Info */}
                <section>
                  <h3 className="tech-label mb-3">MODELO ATIVO</h3>
                  {models.find(m => m.id === selectedModel) && (
                    <div className="p-4 border border-[#262626] bg-[#111111] space-y-3">
                      <h4 className="font-bold text-white text-sm">
                        {models.find(m => m.id === selectedModel)?.name}
                      </h4>
                      <p className="text-xs text-gray-400">
                        {models.find(m => m.id === selectedModel)?.description}
                      </p>
                      <div className="space-y-1">
                        <div className="flex justify-between text-xs">
                          <span className="text-gray-500">Arquitetura</span>
                          <span className="font-mono text-[#00E5FF]">
                            {models.find(m => m.id === selectedModel)?.architecture}
                          </span>
                        </div>
                        <div className="flex justify-between text-xs">
                          <span className="text-gray-500">Dataset</span>
                          <span className="font-mono text-gray-300">
                            {models.find(m => m.id === selectedModel)?.trained_on}
                          </span>
                        </div>
                      </div>
                    </div>
                  )}
                </section>

                {/* Technical Info */}
                <section>
                  <h3 className="tech-label mb-3">SOBRE DWI</h3>
                  <div className="p-4 border border-[#262626] bg-[#111111]">
                    <Tabs defaultValue="b-values" className="w-full">
                      <TabsList className="w-full bg-transparent border-b border-[#262626] rounded-none p-0 h-auto">
                        <TabsTrigger 
                          value="b-values" 
                          className="rounded-none border-b-2 border-transparent data-[state=active]:border-[#F5D000] data-[state=active]:bg-transparent px-3 py-2 text-xs"
                        >
                          B-VALUES
                        </TabsTrigger>
                        <TabsTrigger 
                          value="adc"
                          className="rounded-none border-b-2 border-transparent data-[state=active]:border-[#F5D000] data-[state=active]:bg-transparent px-3 py-2 text-xs"
                        >
                          ADC
                        </TabsTrigger>
                        <TabsTrigger 
                          value="clinical"
                          className="rounded-none border-b-2 border-transparent data-[state=active]:border-[#F5D000] data-[state=active]:bg-transparent px-3 py-2 text-xs"
                        >
                          CLÍNICO
                        </TabsTrigger>
                      </TabsList>
                      <TabsContent value="b-values" className="mt-4">
                        <div className="terminal-text space-y-2">
                          <p><span className="highlight">B0</span> — Sem ponderação de difusão</p>
                          <p><span className="highlight">B400</span> — Difusão leve</p>
                          <p><span className="highlight">B800</span> — Difusão moderada</p>
                          <p><span className="highlight">B1000</span> — Padrão clínico</p>
                          <p><span className="highlight">B1400</span> — Alta sensibilidade</p>
                        </div>
                      </TabsContent>
                      <TabsContent value="adc" className="mt-4">
                        <p className="terminal-text">
                          O <span className="highlight">ADC</span> (Coeficiente de Difusão Aparente) 
                          quantifica a mobilidade molecular da água. Valores baixos indicam 
                          restrição de difusão, comum em tumores e AVCs agudos.
                        </p>
                      </TabsContent>
                      <TabsContent value="clinical" className="mt-4">
                        <p className="terminal-text">
                          <span className="warning">Aviso:</span> Imagens sintéticas são para 
                          pesquisa. Validação clínica necessária antes de uso diagnóstico.
                        </p>
                      </TabsContent>
                    </Tabs>
                  </div>
                </section>

                {/* Generated Images List */}
                {Object.keys(generatedImages).length > 0 && (
                  <section>
                    <h3 className="tech-label mb-3">IMAGENS GERADAS</h3>
                    <div className="space-y-2">
                      {Object.keys(generatedImages).sort((a, b) => Number(a) - Number(b)).map(bValue => (
                        <div 
                          key={bValue}
                          className="flex items-center gap-3 p-3 border border-[#262626] hover:border-[#F5D000] cursor-pointer transition-colors"
                          onClick={() => {
                            setActiveBValue(Number(bValue));
                          }}
                        >
                          <img 
                            src={`data:image/png;base64,${generatedImages[bValue]}`}
                            alt={`B${bValue}`}
                            className="w-12 h-12 object-cover mri-image"
                          />
                          <div className="flex-1">
                            <span className="font-mono text-sm text-white">B{bValue}</span>
                            <p className="text-xs text-gray-500">
                              {bValue === '0' ? 'Baseline' : `${bValue} s/mm²`}
                            </p>
                          </div>
                          <Button
                            size="icon"
                            variant="ghost"
                            className="h-8 w-8 text-gray-400 hover:text-white"
                            onClick={(e) => {
                              e.stopPropagation();
                              downloadImage(bValue);
                            }}
                          >
                            <Download size={14} />
                          </Button>
                        </div>
                      ))}
                    </div>
                  </section>
                )}
              </div>
            </ScrollArea>
          </aside>
        </main>
        )}
      </div>
    </TooltipProvider>
  );
}
