"
I am a fully in-image inference backend driven by llama.cpp via UFFI.

I read a GGUF file directly from disk through libllama (no external
server, no subprocess), then let the Pharo image issue tokenization,
forward-pass and sampling calls against the loaded model.

```smalltalk
| manager engine model |
manager := AIModelManager default.
manager currentBackend: AILocalBackend new.
model := manager loadModel: (FileLocator home / 'models' / 'tiny.gguf') fullName.
engine := AIInferenceEngine default.
engine backend: manager currentBackend.
engine complete: 'Hello World !' model: model name.
```

Loaded models are known by the path of their file. Questions to the same model wait for
each other, and a model loaded before the image was saved is loaded again when first used.

Settings I am not given come from `AIInferenceConfig default`.

Native shim location can be overridden globally via
  AILlamaLibrary libraryPath: '/abs/path/to/libai_llama.so'.
"
Class {
	#name : 'AILocalBackend',
	#superclass : 'AIBackend',
	#instVars : [
		'library',
		'loadedModels',
		'nThreads',
		'contextSize',
		'batchSize',
		'nGpuLayers',
		'useMmap',
		'initializedSession',
		'embeddings',
		'loadLock'
	],
	#category : 'AI-PharoInfer',
	#package : 'AI-PharoInfer'
}

{ #category : 'private' }
AILocalBackend >> buildSampler: options vocab: vocabPtr [

	| lib chain seed |
	lib := self library.
	chain := lib llamaSamplerChainInit.
	self addPenaltiesOf: options to: chain vocab: vocabPtr.

	options topK > 0 ifTrue: [
		lib llamaSamplerChainAddTopK: chain k: options topK ].

	options topP < 1.0 ifTrue: [
		lib
			llamaSamplerChainAddTopP: chain
			p: options topP
			minKeep: 1 ].

	options temperature > 0.0
		ifTrue: [
			lib llamaSamplerChainAddTemp: chain temperature: options temperature.
			seed := options seed ifNil: [ 16rFFFFFFFF ].
			lib llamaSamplerChainAddDist: chain seed: seed ]
		ifFalse: [
			lib llamaSamplerChainAddGreedy: chain ].

	^ chain
]

{ #category : 'accessing' }
AILocalBackend >> batchSize [

	^ batchSize ifNil: [ AIInferenceConfig default batchSize ]
]

{ #category : 'accessing' }
AILocalBackend >> batchSize: anInteger [

	batchSize := anInteger
]

{ #category : 'accessing' }
AILocalBackend >> contextSize [

	^ contextSize ifNil: [ AIInferenceConfig default contextSize ]
]

{ #category : 'accessing' }
AILocalBackend >> contextSize: anInteger [

	contextSize := anInteger
]

{ #category : 'private' }
AILocalBackend >> decodeTokens: tokenArray context: ctxPtr [

	| lib buffer rc |
	lib := self library.
	buffer := FFIExternalArray
		externalNewType: 'int32'
		size: tokenArray size.
	[
		1 to: tokenArray size do: [ :i |
			buffer at: i put: (tokenArray at: i) ].
		rc := self finishing: [
			      lib
				      llamaDecodeTokens: ctxPtr
				      tokens: buffer getHandle
				      nTokens: tokenArray size ].
		rc ~= 0 ifTrue: [
			Error signal: 'llama_decode failed with code ', rc asString ] ]
		ensure: [ buffer free ]
]

{ #category : 'accessing' }
AILocalBackend >> embeddings [

	^ embeddings ifNil: [ false ]
]

{ #category : 'accessing' }
AILocalBackend >> embeddings: aBoolean [

	embeddings := aBoolean
]

{ #category : 'operations' }
AILocalBackend >> generateText: prompt model: aModel options: options [

	| out |
	out := WriteStream on: String new.
	self
		streamText: prompt
		model: aModel
		options: options
		onToken: [ :piece | out nextPutAll: piece ].
	^ out contents
]

{ #category : 'initialization' }
AILocalBackend >> initialize [

	super initialize.
	loadedModels := Dictionary new.
	embeddings := false
]

{ #category : 'private' }
AILocalBackend >> library [

	^ library ifNil: [ library := AILlamaLibrary uniqueInstance ]
]

{ #category : 'accessing' }
AILocalBackend >> nGpuLayers [

	^ nGpuLayers ifNil: [ AIInferenceConfig default gpuLayers ]
]

{ #category : 'accessing' }
AILocalBackend >> nGpuLayers: anInteger [

	nGpuLayers := anInteger
]

{ #category : 'accessing' }
AILocalBackend >> nThreads [

	^ nThreads ifNil: [ AIInferenceConfig default threads ifNil: [ 4 ] ]
]

{ #category : 'accessing' }
AILocalBackend >> nThreads: anInteger [

	nThreads := anInteger
]

{ #category : 'accessing' }
AILocalBackend >> useMmap [

	^ useMmap ifNil: [ true ]
]

{ #category : 'accessing' }
AILocalBackend >> useMmap: aBoolean [

	useMmap := aBoolean
]

{ #category : 'private' }
AILocalBackend >> tokenizeString: aString vocab: vocabPtr addSpecial: addSpecial [

	| lib bytes initialCap buffer written needed tokens |
	lib := self library.
	bytes := aString utf8Encoded.
	initialCap := bytes size + 16 max: 32.
	buffer := FFIExternalArray
		externalNewType: 'int32'
		size: initialCap.
	[
		written := lib
			llamaTokenize: vocabPtr
			textBytes: bytes
			textLen: bytes size
			tokens: buffer getHandle
			nTokensMax: initialCap
			addSpecial: addSpecial
			parseSpecial: true.
		written < 0 ifTrue: [
			needed := written negated.
			buffer free.
			buffer := FFIExternalArray
				externalNewType: 'int32'
				size: needed.
			written := lib
				llamaTokenize: vocabPtr
				textBytes: bytes
				textLen: bytes size
				tokens: buffer getHandle
				nTokensMax: needed
				addSpecial: addSpecial
				parseSpecial: true ].
		tokens := Array new: written.
		1 to: written do: [ :i | tokens at: i put: (buffer at: i) ] ]
		ensure: [ buffer free ].
	^ tokens
]

{ #category : 'private' }
AILocalBackend >> addPenaltiesOf: options to: chain vocab: vocabPtr [
	"A native library built before PharoInfer had penalties lacks the function: it keeps working without them."

	(options repeatPenalty = 1 and: [ options frequencyPenalty = 0 and: [ options presencePenalty = 0 ] ]) ifTrue: [ ^ self ].
	[
		self library
			llamaSamplerChainAddPenalties: chain
			vocab: vocabPtr
			lastN: 64
			repeat: options repeatPenalty
			frequency: options frequencyPenalty
			presence: options presencePenalty ]
		on: SymbolNotFoundError
		do: [ :error |
			self traceCr: 'PharoInfer: penalties are ignored, rebuild the native library with scripts/build-native.sh' ]
]

{ #category : 'private' }
AILocalBackend >> bytesOfToken: tokenId vocab: vocabPtr [
	"A token is a run of bytes, not always whole characters: see AIGeneratedText."

	| buffer written |
	buffer := ByteArray new: 64.
	written := self writeToken: tokenId vocab: vocabPtr into: buffer.
	written < 0 ifTrue: [
		buffer := ByteArray new: written negated.
		written := self writeToken: tokenId vocab: vocabPtr into: buffer ].
	^ buffer first: (written max: 0)
]

{ #category : 'private' }
AILocalBackend >> writeToken: tokenId vocab: vocabPtr into: buffer [
	^ self library
		  llamaTokenToPiece: vocabPtr
		  token: tokenId
		  buf: buffer
		  length: buffer size
		  lstrip: 0
		  special: false
]

{ #category : 'private' }
AILocalBackend >> decodePrompt: tokens with: handle [
	"Read the prompt in batches: llama_decode refuses more than n_batch tokens at once."

	tokens ifEmpty: [ Error signal: 'The prompt is empty' ].
	tokens size > handle contextSize ifTrue: [
		Error signal: ('The prompt has {1} tokens but the context holds {2}. Use a larger contextSize: and load the model again.'
				 format: {
						 tokens size.
						 handle contextSize }) ].
	self library llamaKvSelfClear: handle ctxPtr.
	1 to: tokens size by: handle batchSize do: [ :start |
		handle ensureUsable.
		self
			decodeTokens: (tokens copyFrom: start to: (start + handle batchSize - 1 min: tokens size))
			context: handle ctxPtr ]
]

{ #category : 'private' }
AILocalBackend >> ensureBackendInitialized [
	"Native state does not survive the end of the Pharo session."

	| session |
	session := SessionManager default currentSession.
	initializedSession == session ifTrue: [ ^ self ].
	self library llamaBackendInit.
	initializedSession := session
]

{ #category : 'private' }
AILocalBackend >> handleFor: aModel [
	"The handle of a loaded model. After an image restart its pointers are dead, so load it again."

	| handle |
	handle := loadedModels at: (self keyOf: aModel) ifAbsent: [ Error signal: 'Model not loaded: ' , aModel name ].
	handle isStale ifFalse: [ ^ handle ].
	self loadModel: aModel.
	^ loadedModels at: (self keyOf: aModel)
]

{ #category : 'private' }
AILocalBackend >> keyOf: aModel [
	"Different files may give models the same name."

	^ aModel path
		  ifNil: [ aModel name ]
		  ifNotNil: [ :path | path asFileReference fullName ]
]

{ #category : 'private' }
AILocalBackend >> loadLock [
	^ loadLock ifNil: [ loadLock := Mutex new ]
]

{ #category : 'operations' }
AILocalBackend >> generateEmbeddings: text model: aModel [
	"Answer one vector for the whole text. Build the backend with #embeddings: true
	 before loading the model if you intend to use this method."

	| handle |
	handle := self handleFor: aModel.
	^ handle critical: [
		  | tokens |
		  tokens := self
			            tokenizeString: text
			            vocab: (self library llamaModelGetVocab: handle modelPtr)
			            addSpecial: true.
		  tokens size > handle batchSize ifTrue: [
			  Error signal: ('The text has {1} tokens but an embedding is computed in one batch of {2}. Use a larger batchSize: and load the model again.'
					   format: {
							   tokens size.
							   handle batchSize }) ].
		  self decodePrompt: tokens with: handle.
		  self embeddingOf: tokens size with: handle ]
]

{ #category : 'operations' }
AILocalBackend >> loadModel: aModel [
	self loadLock critical: [
		| handle |
		handle := loadedModels at: (self keyOf: aModel) ifAbsent: [ nil ].
		(handle isNil or: [ handle isStale ]) ifTrue: [
			self finishing: [ loadedModels at: (self keyOf: aModel) put: (self newHandleFor: aModel) ] ] ]
]

{ #category : 'private' }
AILocalBackend >> newHandleFor: aModel [
	| modelPtr ctxPtr path |
	aModel path ifNil: [ Error signal: 'Model has no path: ' , aModel name ].
	aModel path exists ifFalse: [ Error signal: 'Model file not found: ' , aModel path fullName ].
	aModel format ifNil: [ aModel format: (AIModelFormat detectFromFile: aModel path) ].
	aModel format extension = 'gguf' ifFalse: [
		Error signal: 'Only GGUF models can be loaded by AILocalBackend: ' , aModel path fullName ].

	self ensureBackendInitialized.
	path := aModel path fullName.
	modelPtr := self library llamaModelLoadFromFile: path nGpuLayers: self nGpuLayers useMmap: self useMmap.
	modelPtr isNull ifTrue: [ Error signal: 'llama_model_load_from_file failed for: ' , path ].

	ctxPtr := self library
		          llamaInitFromModel: modelPtr
		          contextSize: self contextSize
		          batchSize: self batchSize
		          threads: self nThreads
		          embeddings: self embeddings.
	ctxPtr isNull ifTrue: [
		self library llamaModelFree: modelPtr.
		Error signal: 'llama_init_from_model failed for: ' , path ].

	"llama.cpp may adjust the context size, and never takes batches larger than the context."
	^ AILocalModelHandle new
		  library: self library;
		  modelPtr: modelPtr;
		  ctxPtr: ctxPtr;
		  path: path;
		  contextSize: (self library llamaNCtx: ctxPtr);
		  batchSize: (self batchSize min: (self library llamaNCtx: ctxPtr));
		  yourself
]

{ #category : 'operations' }
AILocalBackend >> streamText: prompt model: aModel options: options onToken: aBlock [
	"Evaluate aBlock with each piece of the answer. The answer ends when the model ends it,
	 at a stop sequence, after maxTokens, or when the context is full."

	| handle |
	handle := self handleFor: aModel.
	handle critical: [ self stream: prompt with: handle options: options onToken: aBlock ]
]

{ #category : 'private' }
AILocalBackend >> stream: prompt with: handle options: options onToken: aBlock [
	| lib vocab tokens sampler text generated room |
	lib := self library.
	vocab := lib llamaModelGetVocab: handle modelPtr.
	tokens := self tokenizeString: prompt vocab: vocab addSpecial: true.
	self decodePrompt: tokens with: handle.

	text := AIGeneratedText stoppingAt: options stopSequences onText: aBlock.
	generated := 0.
	room := handle contextSize - tokens size.
	sampler := self buildSampler: options vocab: vocab.
	[
		| finished |
		finished := options maxTokens < 1.
		[ finished ] whileFalse: [
			| token |
			"aBlock may have let another process unload the model."
			handle ensureUsable.
			"llama_sampler_sample already accepts the token: accepting it again would make the penalties drift."
			token := self finishing: [ lib llamaSamplerSample: sampler context: handle ctxPtr idx: -1 ].
			token < 0 ifTrue: [ Error signal: 'This model cannot write text: it only computes embeddings.' ].
			finished := lib llamaVocabIsEog: vocab token: token.
			finished ifFalse: [
				text addBytes: (self bytesOfToken: token vocab: vocab).
				generated := generated + 1.
				finished := text isStopped or: [ generated >= options maxTokens or: [ generated > room ] ].
				finished ifFalse: [
					handle ensureUsable.
					self decodeTokens: { token } context: handle ctxPtr ] ] ].
		text flush ] ensure: [ lib llamaSamplerFree: sampler ]
]

{ #category : 'operations' }
AILocalBackend >> unloadModel: aModel [
	"An answer in progress stops with an error; the memory is freed once it has."

	| handle |
	handle := loadedModels removeKey: (self keyOf: aModel) ifAbsent: [ ^ self ].
	handle close
]

{ #category : 'private' }
AILocalBackend >> embeddingOf: tokenCount with: handle [
	| buffer size |
	size := self library llamaModelNEmbd: handle modelPtr.
	buffer := FFIExternalArray externalNewType: 'float32' size: size.
	^ [
	  | found |
	  found := [ self library llamaTextEmbedding: handle ctxPtr nTokens: tokenCount into: buffer getHandle ]
		           on: SymbolNotFoundError
		           do: [ Error signal: 'The native library is too old for embeddings: rebuild it with scripts/build-native.sh' ].
	  found ifFalse: [ Error signal: 'No embeddings: create the backend with #embeddings: true before loading the model.' ].
	  (1 to: size) asArray collect: [ :i | buffer at: i ] ] ensure: [ buffer free ]
]

{ #category : 'private' }
AILocalBackend >> finishing: aBlock [
	"Evaluate aBlock, which makes a long native call, to its end even if my process is terminated,
	 as when the user cancels. The call runs on another thread: unwinding before it returns
	 would free memory it is still using."

	| finished done failure result |
	finished := false.
	done := Semaphore new.
	[
		[ result := aBlock value ]
			on: Error
			do: [ :error | failure := error ].
		finished := true.
		done signal ] forkAt: Processor activePriority.
	[ done wait ] ifCurtailed: [ [ finished ] whileFalse: [ (Delay forMilliseconds: 1) wait ] ].
	failure ifNotNil: [ failure signal ].
	^ result
]
