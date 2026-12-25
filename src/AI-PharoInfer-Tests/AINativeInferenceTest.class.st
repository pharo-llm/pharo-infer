"
I run real inference through llama.cpp. I am skipped unless the native library is installed
(`sh scripts/build-native.sh`) and the environment variable PHARO_INFER_TEST_MODEL gives the
path of a small GGUF model. A good one, about 1 MB, is stories260K.gguf from
https://huggingface.co/ggml-org/models/tree/main/tinyllamas
"
Class {
	#name : 'AINativeInferenceTest',
	#superclass : 'TestCase',
	#instVars : [
		'backend',
		'model'
	],
	#category : 'AI-PharoInfer-Tests-Tests',
	#package : 'AI-PharoInfer-Tests',
	#tag : 'Tests'
}

{ #category : 'testing' }
AINativeInferenceTest class >> isAvailable [
	| file |
	file := self modelFile.
	^ file notNil and: [
		  file exists and: [
			  [
			  AILlamaLibrary uniqueInstance llamaBackendInit.
			  true ]
				  on: Error
				  do: [ false ] ] ]
]

{ #category : 'accessing' }
AINativeInferenceTest class >> modelFile [
	^ (OSEnvironment current at: 'PHARO_INFER_TEST_MODEL' ifAbsent: [ nil ]) ifNotNil: [ :path | path asFileReference ]
]

{ #category : 'private' }
AINativeInferenceTest >> ask: aString with: options [
	^ backend generateText: aString model: model options: options
]

{ #category : 'private' }
AINativeInferenceTest >> greedy [
	^ AIGenerationOptions default
		  temperature: 0.0;
		  maxTokens: 40;
		  yourself
]

{ #category : 'running' }
AINativeInferenceTest >> setUp [
	super setUp.
	self class isAvailable ifFalse: [
		^ self skip: 'Needs the native library and PHARO_INFER_TEST_MODEL, the path of a small GGUF model' ].
	backend := AILocalBackend new
		           contextSize: 256;
		           yourself.
	model := AIModel fromFile: self class modelFile.
	model backend: backend.
	model load
]

{ #category : 'running' }
AINativeInferenceTest >> tearDown [
	model ifNotNil: [ model unload ].
	super tearDown
]

{ #category : 'tests' }
AINativeInferenceTest >> testDamagedModelIsAnError [
	| damaged other |
	damaged := FileLocator temp asFileReference / ('damaged-' , UUID new asString36 , '.gguf').
	[
		self class modelFile binaryReadStreamDo: [ :in |
			damaged binaryWriteStreamDo: [ :out | out nextPutAll: (in next: 20000) ] ].
		other := AIModel fromFile: damaged.
		other backend: backend.
		self should: [ other load ] raise: Error.
		self deny: other isLoaded ] ensure: [ damaged ensureDelete ]
]

{ #category : 'tests' }
AINativeInferenceTest >> testEmbeddingsDependOnTheWholeText [
	"Both texts start with the same words, so an embedding of the first token alone is identical."

	| generator first second |
	model unload.
	backend := AILocalBackend new
		           embeddings: true;
		           yourself.
	model backend: backend.
	model load.
	generator := AIEmbeddingsGenerator forModel: model.
	first := generator embed: 'The cat sleeps on the warm bed'.
	second := generator embed: 'The cat went to buy a red car'.
	self assert: first size > 1.
	self assert: (generator cosineSimilarity: first with: first) closeTo: 1.0.
	self deny: first equals: second
]

{ #category : 'tests' }
AINativeInferenceTest >> testGreedyAnswerIsRepeatable [
	| answer |
	answer := self ask: 'Once upon a time' with: self greedy.
	self assert: answer size > 10.
	self assert: (self ask: 'Once upon a time' with: self greedy) equals: answer
]

{ #category : 'tests' }
AINativeInferenceTest >> testLoadingAndUnloadingManyTimes [
	10 timesRepeat: [
		model unload.
		model load.
		self assert: (self ask: 'Once' with: (self greedy
					 maxTokens: 3;
					 yourself)) notEmpty ]
]

{ #category : 'tests' }
AINativeInferenceTest >> testModelInAFolderWithAccents [
	| folder copy other |
	folder := FileLocator temp asFileReference / ('mod' , (String with: (Character value: 232)) , 'les-' , UUID new asString36).
	folder ensureCreateDirectory.
	[
		copy := folder / 'tiny.gguf'.
		self class modelFile copyTo: copy.
		other := AIModel fromFile: copy.
		other backend: backend.
		other load.
		self assert: (backend generateText: 'Once' model: other options: self greedy) notEmpty.
		other unload ] ensure: [ folder ensureDeleteAll ]
]

{ #category : 'tests' }
AINativeInferenceTest >> testPromptLargerThanTheContextIsAnErrorAndTheNextOneWorks [
	"Fits in one batch of 512 tokens, not in the context of 256."

	| long |
	long := String new: 400 withAll: $x.
	self should: [ self ask: long with: self greedy ] raise: Error.
	self assert: (self ask: 'Once upon a time' with: self greedy) notEmpty
]

{ #category : 'tests' }
AINativeInferenceTest >> testRepeatPenaltyChangesTheAnswer [
	self
		deny: (self ask: 'Once upon a time' with: (self greedy
					 repeatPenalty: 1.0;
					 yourself))
		equals: (self ask: 'Once upon a time' with: (self greedy
					 repeatPenalty: 2.0;
					 yourself))
]

{ #category : 'tests' }
AINativeInferenceTest >> testSeedDecidesTheAnswer [
	| answers |
	answers := #( 1 1 2 3 4 ) collect: [ :seed |
		           self ask: 'Once upon a time' with: (self greedy
				            temperature: 1.0;
				            seed: seed;
				            yourself) ].
	self assert: answers first equals: answers second.
	self assert: answers asSet size > 1
]

{ #category : 'tests' }
AINativeInferenceTest >> testStreamedPiecesMakeTheWholeAnswer [
	| pieces |
	pieces := OrderedCollection new.
	backend
		streamText: 'Once upon a time'
		model: model
		options: self greedy
		onToken: [ :piece | pieces add: piece ].
	self assert: pieces size > 5.
	self assert: ('' join: pieces) equals: (self ask: 'Once upon a time' with: self greedy)
]

{ #category : 'tests' }
AINativeInferenceTest >> testTemperatureMayBeAnInteger [
	self assert: (self ask: 'Once upon a time' with: (self greedy
				 temperature: 1;
				 topP: 1;
				 yourself)) notEmpty
]

{ #category : 'tests' }
AINativeInferenceTest >> testTextSurvivesTokenization [
	"Characters without a token of their own come back in pieces."

	| text vocab pieces generated |
	text := String withAll: { $a. (Character value: 233). (Character value: 16r6F22). (Character value: 16r1F980) }.
	vocab := AILlamaLibrary uniqueInstance llamaModelGetVocab: (backend handleFor: model) modelPtr.
	pieces := OrderedCollection new.
	generated := AIGeneratedText stoppingAt: #(  ) onText: [ :piece | pieces add: piece ].
	(backend tokenizeString: text vocab: vocab addSpecial: false) do: [ :each |
		generated addBytes: (backend bytesOfToken: each vocab: vocab) ].
	generated flush.
	self assert: ('' join: pieces) trimLeft equals: text
]

{ #category : 'tests' }
AINativeInferenceTest >> testPromptLongerThanTheBatch [
	"The answer must not depend on how the prompt was cut into batches."

	| answers prompt |
	prompt := 'Once upon a time there was a big dog. The dog liked to run in the park with a red ball. One day'.
	answers := #( 8 256 ) collect: [ :size |
		           model unload.
		           backend batchSize: size.
		           model load.
		           self ask: prompt with: self greedy ].
	self assert: answers first notEmpty.
	self assert: answers first equals: answers second
]

{ #category : 'tests' }
AINativeInferenceTest >> testInterleavedStreamsDoNotMix [
	| prompts alone together done |
	prompts := #( 'Once upon a time' 'The big dog' ).
	alone := prompts collect: [ :each | self ask: each with: self greedy ].
	together := Array new: 2.
	done := Semaphore new.
	prompts doWithIndex: [ :each :index |
		[
			together at: index put: (String streamContents: [ :stream |
						 backend
							 streamText: each
							 model: model
							 options: self greedy
							 onToken: [ :piece |
								 stream nextPutAll: piece.
								 Processor yield ] ]).
			done signal ] fork ].
	2 timesRepeat: [ self deny: (done waitTimeoutSeconds: 10) ].
	self assert: together equals: alone
]

{ #category : 'tests' }
AINativeInferenceTest >> testEmbeddingBackendCanAlsoWrite [
	| answer |
	answer := self ask: 'Once upon a time' with: self greedy.
	model unload.
	backend embeddings: true.
	model load.
	self assert: (self ask: 'Once upon a time' with: self greedy) equals: answer
]

{ #category : 'tests' }
AINativeInferenceTest >> testCancellingAtAnyMomentIsSafe [
	"The process of an answer is terminated while llama.cpp works on another thread."

	| answer |
	answer := self ask: 'Once upon a time' with: self greedy.
	1 to: 15 do: [ :milliseconds |
		| process |
		process := [ self ask: 'The big dog' with: self greedy ] fork.
		(Delay forMilliseconds: milliseconds) wait.
		process terminate.
		self assert: (self ask: 'Once upon a time' with: self greedy) equals: answer ]
]
