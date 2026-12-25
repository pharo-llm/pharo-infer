"
I stand in for `AILlamaLibrary` so the logic of `AILocalBackend` can be tested without
llama.cpp, and more strictly than with it: whatever would crash the process or corrupt
memory in the real library signals an error whose text starts with 'NATIVE CRASH'.

Each of my tokens is one UTF-8 byte. Real vocabularies also split characters that way
when a character, such as an emoji, has no token of its own.

As with the real library, decoding and sampling let other Pharo processes run meanwhile.
I remember my crashes, since the process that caused one may be gone.
"
Class {
	#name : 'AIFakeLlamaLibrary',
	#superclass : 'Object',
	#instVars : [
		'liveModels',
		'liveContexts',
		'liveSamplers',
		'lastAddress',
		'failsToCreateContexts',
		'answerBlock',
		'penalties',
		'crashes'
	],
	#category : 'AI-PharoInfer-Tests-Mock',
	#package : 'AI-PharoInfer-Tests',
	#tag : 'Mock'
}

{ #category : 'scripting' }
AIFakeLlamaLibrary >> answer: aString [
	self answerWith: [ :prompt | aString ]
]

{ #category : 'scripting' }
AIFakeLlamaLibrary >> answerWith: aBlock [
	"aBlock receives the prompt and answers what the model writes."

	answerBlock := aBlock
]

{ #category : 'private' }
AIFakeLlamaLibrary >> contextAt: aPointer [
	^ liveContexts at: aPointer ifAbsent: [ self crash: 'context used after it was freed, or never created' ]
]

{ #category : 'private' }
AIFakeLlamaLibrary >> crash: aString [
	"The real library would take the whole image down here."

	crashes add: aString.
	Error signal: 'NATIVE CRASH: ' , aString
]

{ #category : 'vocab' }
AIFakeLlamaLibrary >> endOfText [
	^ 256
]

{ #category : 'scripting' }
AIFakeLlamaLibrary >> failsToCreateContexts: aBoolean [
	failsToCreateContexts := aBoolean
]

{ #category : 'initialization' }
AIFakeLlamaLibrary >> initialize [
	super initialize.
	liveModels := Dictionary new.
	liveContexts := Dictionary new.
	liveSamplers := Set new.
	lastAddress := 4096.
	crashes := OrderedCollection new.
	failsToCreateContexts := false.
	answerBlock := [ :prompt | 'ok' ]
]

{ #category : 'accessing' }
AIFakeLlamaLibrary >> liveContexts [
	^ liveContexts
]

{ #category : 'accessing' }
AIFakeLlamaLibrary >> liveModels [
	^ liveModels
]

{ #category : 'accessing' }
AIFakeLlamaLibrary >> liveSamplers [
	^ liveSamplers
]

{ #category : 'backend' }
AIFakeLlamaLibrary >> llamaBackendInit [

]

{ #category : 'context' }
AIFakeLlamaLibrary >> llamaDecodeTokens: ctxPtr tokens: tokensBuffer nTokens: nTokens [
	"As llama_decode: -1 for a batch it refuses, 1 when the context has no room left."

	| context |
	context := self contextAt: ctxPtr.
	(nTokens between: 1 and: (context at: #batch)) ifFalse: [ ^ -1 ].
	^ self whileUsing: context do: [
		  tokensBuffer isNull ifTrue: [ self crash: 'tokens freed during the call' ].
		  (context at: #tokens) size + nTokens > (context at: #size)
			  ifTrue: [ 1 ]
			  ifFalse: [
				  1 to: nTokens do: [ :i | (context at: #tokens) add: (tokensBuffer int32AtOffset: i - 1 * 4) ].
				  0 ] ]
]

{ #category : 'context' }
AIFakeLlamaLibrary >> llamaFree: ctxPtr [
	liveContexts removeKey: ctxPtr ifAbsent: [ self crash: 'context freed twice' ]
]

{ #category : 'context' }
AIFakeLlamaLibrary >> llamaInitFromModel: modelPtr contextSize: nCtx batchSize: nBatch threads: nThreads embeddings: embeddingsEnabled [
	| pointer |
	failsToCreateContexts ifTrue: [ ^ ExternalAddress null ].
	pointer := self newPointer.
	liveContexts at: pointer put: (Dictionary new
			 at: #size put: nCtx;
			 at: #batch put: nBatch;
			 at: #busy put: false;
			 at: #tokens put: OrderedCollection new;
			 at: #answer put: nil;
			 yourself).
	^ pointer
]

{ #category : 'context' }
AIFakeLlamaLibrary >> llamaKvSelfClear: ctxPtr [
	(self contextAt: ctxPtr)
		at: #tokens put: OrderedCollection new;
		at: #answer put: nil
]

{ #category : 'model' }
AIFakeLlamaLibrary >> llamaModelFree: modelPtr [
	liveModels removeKey: modelPtr ifAbsent: [ self crash: 'model freed twice' ]
]

{ #category : 'model' }
AIFakeLlamaLibrary >> llamaModelGetVocab: modelPtr [
	(liveModels includesKey: modelPtr) ifFalse: [ self crash: 'model used after it was freed, or never loaded' ].
	^ modelPtr
]

{ #category : 'model' }
AIFakeLlamaLibrary >> llamaModelLoadFromFile: pathString nGpuLayers: nGpuLayers useMmap: useMmap [
	| pointer |
	pointer := self newPointer.
	liveModels at: pointer put: pathString.
	^ pointer
]

{ #category : 'sampling' }
AIFakeLlamaLibrary >> llamaSamplerChainAddDist: chainPtr seed: seed [

]

{ #category : 'sampling' }
AIFakeLlamaLibrary >> llamaSamplerChainAddGreedy: chainPtr [

]

{ #category : 'sampling' }
AIFakeLlamaLibrary >> llamaSamplerChainAddTemp: chainPtr temperature: temperature [

]

{ #category : 'sampling' }
AIFakeLlamaLibrary >> llamaSamplerChainAddTopK: chainPtr k: k [

]

{ #category : 'sampling' }
AIFakeLlamaLibrary >> llamaSamplerChainAddTopP: chainPtr p: p minKeep: minKeep [

]

{ #category : 'sampling' }
AIFakeLlamaLibrary >> llamaSamplerChainInit [
	^ liveSamplers add: self newPointer
]

{ #category : 'sampling' }
AIFakeLlamaLibrary >> llamaSamplerFree: samplerPtr [
	liveSamplers remove: samplerPtr ifAbsent: [ self crash: 'sampler freed twice' ]
]

{ #category : 'sampling' }
AIFakeLlamaLibrary >> llamaSamplerSample: samplerPtr context: ctxPtr idx: idx [
	| context answer |
	context := self contextAt: ctxPtr.
	(context at: #tokens) ifEmpty: [ self crash: 'sampling before anything was decoded' ].
	^ self whileUsing: context do: [
		  (liveSamplers includes: samplerPtr) ifFalse: [ self crash: 'sampler freed during the call' ].
		  answer := context at: #answer.
		  answer ifNil: [
			  answer := (answerBlock value: (context at: #tokens) asByteArray utf8Decoded) utf8Encoded readStream.
			  context at: #answer put: answer ].
		  answer next ifNil: [ self endOfText ] ]
]

{ #category : 'tokenization' }
AIFakeLlamaLibrary >> llamaTokenToPiece: vocabPtr token: aToken buf: aBuffer length: bufLen lstrip: lstrip special: special [
	aBuffer at: 1 put: aToken.
	^ 1
]

{ #category : 'tokenization' }
AIFakeLlamaLibrary >> llamaTokenize: vocabPtr textBytes: textBytes textLen: textLen tokens: tokensBuffer nTokensMax: nTokensMax addSpecial: addSpecial parseSpecial: parseSpecial [
	textLen > nTokensMax ifTrue: [ ^ textLen negated ].
	1 to: textLen do: [ :i | tokensBuffer int32AtOffset: i - 1 * 4 put: (textBytes at: i) ].
	^ textLen
]

{ #category : 'vocab' }
AIFakeLlamaLibrary >> llamaVocabIsEog: vocabPtr token: aToken [
	^ aToken = self endOfText
]

{ #category : 'private' }
AIFakeLlamaLibrary >> newPointer [
	lastAddress := lastAddress + 16.
	^ ExternalAddress fromAddress: lastAddress
]

{ #category : 'context' }
AIFakeLlamaLibrary >> llamaNCtx: ctxPtr [
	^ (self contextAt: ctxPtr) at: #size
]

{ #category : 'sampling' }
AIFakeLlamaLibrary >> llamaSamplerChainAddPenalties: chainPtr vocab: vocabPtr lastN: lastN repeat: repeatPenalty frequency: frequencyPenalty presence: presencePenalty [
	penalties := { repeatPenalty. frequencyPenalty. presencePenalty }
]

{ #category : 'accessing' }
AIFakeLlamaLibrary >> penalties [
	^ penalties
]

{ #category : 'accessing' }
AIFakeLlamaLibrary >> crashes [
	^ crashes
]

{ #category : 'testing' }
AIFakeLlamaLibrary >> isBusy [
	^ liveContexts anySatisfy: [ :each | each at: #busy ]
]

{ #category : 'private' }
AIFakeLlamaLibrary >> whileUsing: aContext do: aBlock [
	"The context must be used by one thread at a time, and outlive the call."

	(aContext at: #busy) ifTrue: [ self crash: 'two threads use the same context' ].
	aContext at: #busy put: true.
	(Delay forMilliseconds: 2) wait.
	aContext at: #busy put: false.
	(liveContexts includes: aContext) ifFalse: [ self crash: 'context freed during a call' ].
	^ aBlock value
]
