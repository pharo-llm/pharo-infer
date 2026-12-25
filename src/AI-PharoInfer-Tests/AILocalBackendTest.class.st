"
I test the logic of `AILocalBackend` against `AIFakeLlamaLibrary`: memory, limits,
concurrency and text decoding. `AINativeInferenceTest` covers the real library.
"
Class {
	#name : 'AILocalBackendTest',
	#superclass : 'TestCase',
	#instVars : [
		'library',
		'backend',
		'directory',
		'manager',
		'model'
	],
	#category : 'AI-PharoInfer-Tests-Tests',
	#package : 'AI-PharoInfer-Tests',
	#tag : 'Tests'
}

{ #category : 'private' }
AILocalBackendTest >> ask: aString [
	^ backend generateText: aString model: model options: AIGenerationOptions default
]

{ #category : 'private' }
AILocalBackendTest >> newBackend [
	"There is no public way to choose the library of a backend."

	^ AILocalBackend new
		  instVarNamed: 'library' put: library;
		  yourself
]

{ #category : 'private' }
AILocalBackendTest >> newFile: aPath [
	| file |
	file := directory / aPath.
	file parent ensureCreateDirectory.
	file ensureCreateFile.
	^ file
]

{ #category : 'running' }
AILocalBackendTest >> setUp [
	super setUp.
	library := AIFakeLlamaLibrary new.
	backend := self newBackend.
	directory := FileLocator temp asFileReference / ('pharo-infer-' , UUID new asString36).
	directory ensureCreateDirectory.
	manager := AIModelManager new
		           currentBackend: backend;
		           yourself.
	model := manager loadModel: (self newFile: 'a/model.gguf') fullName
]

{ #category : 'running' }
AILocalBackendTest >> tearDown [
	directory ensureDeleteAll.
	self assert: library crashes asArray equals: #(  ).
	super tearDown
]

{ #category : 'tests' }
AILocalBackendTest >> testAnswerIsTheTextOfTheModel [
	library answerWith: [ :prompt | prompt reversed ].
	self assert: (self ask: 'hello') equals: 'olleh'.
	self assert: (self ask: 'again') equals: 'niaga'.
	self assert: library liveSamplers isEmpty
]

{ #category : 'tests' }
AILocalBackendTest >> testCharactersSplitAcrossTokensAreNotBroken [
	| text pieces |
	text := String withAll: { $d. (Character value: 233). (Character value: 16r6F22). (Character value: 16r1F980) }.
	library answer: text.
	pieces := OrderedCollection new.
	backend
		streamText: 'hi'
		model: model
		options: AIGenerationOptions default
		onToken: [ :piece | pieces add: piece ].
	self assert: ('' join: pieces) equals: text
]

{ #category : 'tests' }
AILocalBackendTest >> testConcurrentAnswersDoNotMix [
	"Showing each piece lets other processes run, so a second chat can start before the first ends."

	| answers done |
	library answerWith: [ :prompt | prompt , prompt ].
	answers := Dictionary new.
	done := Semaphore new.
	#( 'first' 'second' 'third' ) do: [ :each |
		[
			answers at: each put: (String streamContents: [ :stream |
						 [
							 backend
								 streamText: each
								 model: model
								 options: AIGenerationOptions default
								 onToken: [ :piece |
									 stream nextPutAll: piece.
									 Processor yield ] ]
							 on: Error
							 do: [ :error | stream nextPutAll: error messageText ] ]).
			done signal ] fork ].
	3 timesRepeat: [ self deny: (done waitTimeoutSeconds: 5) ].
	#( 'first' 'second' 'third' ) do: [ :each | self assert: (answers at: each) equals: each , each ]
]

{ #category : 'tests' }
AILocalBackendTest >> testFailingToCreateAContextFreesTheModel [
	| other |
	other := AIModel fromFile: (self newFile: 'other.gguf').
	other backend: backend.
	library failsToCreateContexts: true.
	self should: [ other load ] raise: Error.
	self deny: other isLoaded.
	self assert: library liveModels size equals: 1.

	library failsToCreateContexts: false.
	other load.
	self assert: other isLoaded
]

{ #category : 'tests' }
AILocalBackendTest >> testFullContextKeepsTheTextAlreadyGenerated [
	backend := self newBackend
		           contextSize: 20;
		           yourself.
	backend loadModel: model.
	library answer: (String new: 100 withAll: $y).
	self assert: ((self ask: '0123456789') beginsWith: 'yyyyyyyyyy')
]

{ #category : 'tests' }
AILocalBackendTest >> testLeavingTheTokenBlockFreesTheSampler [
	"Stopping a stream early, by a failure or by unwinding, must not leak native memory."

	library answer: 'a long answer'.
	self
		should: [
			backend
				streamText: 'hi'
				model: model
				options: AIGenerationOptions default
				onToken: [ :piece | Error signal: 'stop' ] ]
		raise: Error.
	self assert: library liveSamplers isEmpty.
	library answer: 'fresh'.
	self assert: (self ask: 'hi') equals: 'fresh'
]

{ #category : 'tests' }
AILocalBackendTest >> testMaxTokensBoundsTheAnswer [
	library answer: 'abcdefghij'.
	self
		assert: (backend
				 generateText: 'hi'
				 model: model
				 options: (AIGenerationOptions default
						  maxTokens: 4;
						  yourself))
		equals: 'abcd'
]

{ #category : 'tests' }
AILocalBackendTest >> testModelIsReloadedAfterTheImageRestarts [
	"Pharo sets every external address to null when a saved image starts again."

	| handle engine |
	handle := backend handleFor: model.
	handle
		modelPtr: ExternalAddress null;
		ctxPtr: ExternalAddress null.
	engine := AIInferenceEngine new
		          modelManager: manager;
		          yourself.
	self assert: (engine complete: 'hi' model: model name) equals: 'ok'
]

{ #category : 'tests' }
AILocalBackendTest >> testModelsWithTheSameFileNameAreNotConfused [
	"Loading b/model.gguf after a/model.gguf must not silently keep answering with a."

	| file |
	file := self newFile: 'b/model.gguf'.
	manager loadModel: file fullName.
	self assert: (library liveModels values includes: file fullName)
]

{ #category : 'tests' }
AILocalBackendTest >> testNewBackendFollowsTheInferenceConfig [
	"AIInferenceConfig says it is used when instantiating a local backend."

	| config original fresh |
	config := AIInferenceConfig default.
	original := { config contextSize. config batchSize. config gpuLayers }.
	[
		config contextSize: 4096; batchSize: 256; gpuLayers: 7.
		fresh := AILocalBackend new.
		self assert: { fresh contextSize. fresh batchSize. fresh nGpuLayers } equals: #( 4096 256 7 ) ] ensure: [
		config contextSize: original first; batchSize: original second; gpuLayers: original third ]
]

{ #category : 'tests' }
AILocalBackendTest >> testPromptLargerThanTheContextIsAnErrorAndTheNextOneWorks [
	backend := self newBackend
		           contextSize: 32;
		           yourself.
	backend loadModel: model.
	self should: [ self ask: (String new: 100 withAll: $x) ] raise: Error.
	self assert: (self ask: 'short') equals: 'ok'
]

{ #category : 'tests' }
AILocalBackendTest >> testPromptLongerThanTheBatchIsDecodedInSeveralBatches [
	"llama_decode refuses more tokens than n_batch, 512 by default: about a page of text."

	backend := self newBackend
		           batchSize: 16;
		           yourself.
	backend loadModel: model.
	library answerWith: [ :prompt | prompt size printString ].
	self assert: (self ask: (String new: 100 withAll: $x)) equals: '100'
]

{ #category : 'tests' }
AILocalBackendTest >> testStopSequenceEndsTheAnswer [
	library answer: 'Fine, thanks.' , String lf , 'User: and you?'.
	self
		assert: (backend
				 generateText: 'How are you?'
				 model: model
				 options: (AIGenerationOptions default
						  stopSequences: { (String lf , 'User:') };
						  yourself))
		equals: 'Fine, thanks.'
]

{ #category : 'tests' }
AILocalBackendTest >> testUnloadFreesEverythingOnce [
	model unload.
	model unload.
	backend unloadModel: model.
	self assert: library liveModels isEmpty.
	self assert: library liveContexts isEmpty.
	self should: [ self ask: 'hi' ] raise: Error
]

{ #category : 'tests' }
AILocalBackendTest >> testUnloadingDuringAGenerationDoesNotUseFreedMemory [
	"The user closes the model while it is still writing."

	| outcome started done |
	library answer: (String new: 50 withAll: $z).
	started := Semaphore new.
	done := Semaphore new.
	[
		outcome := [
		           backend
			           streamText: 'hi'
			           model: model
			           options: AIGenerationOptions default
			           onToken: [ :piece |
				           started signal.
				           Processor yield ].
		           'finished' ]
			           on: Error
			           do: [ :error | error messageText ].
		done signal ] fork.
	started wait.
	model unload.
	self deny: (done waitTimeoutSeconds: 5).
	self deny: (outcome beginsWith: 'NATIVE CRASH')
]

{ #category : 'tests' }
AILocalBackendTest >> testAskingFromATokenBlockIsAnError [
	"The context is in the middle of an answer: waiting for its end would never end."

	library answer: 'abc'.
	self
		should: [
			backend
				streamText: 'hi'
				model: model
				options: AIGenerationOptions default
				onToken: [ :piece | self ask: 'nested' ] ]
		raise: Error
		whoseDescriptionIncludes: 'already answering'
		description: 'a nested question must be refused'.
	self assert: (self ask: 'after') equals: 'abc'
]

{ #category : 'tests' }
AILocalBackendTest >> testUnloadingFromATokenBlockFreesTheModelAfterwards [
	library answer: 'abc'.
	self
		should: [
			backend
				streamText: 'hi'
				model: model
				options: AIGenerationOptions default
				onToken: [ :piece | model unload ] ]
		raise: Error.
	self assert: library liveModels isEmpty.
	self assert: library liveContexts isEmpty.
	model load.
	self assert: (self ask: 'hi') equals: 'abc'
]

{ #category : 'tests' }
AILocalBackendTest >> testPenaltiesReachTheSampler [
	backend generateText: 'hi' model: model options: (AIGenerationOptions default
			 repeatPenalty: 1.3;
			 frequencyPenalty: 0.2;
			 presencePenalty: 0.1;
			 yourself).
	self assert: library penalties equals: #( 1.3 0.2 0.1 )
]

{ #category : 'tests' }
AILocalBackendTest >> testDiscoveringAgainKeepsTheLoadedModel [
	"ChatPharo looks for models before every question."

	manager discoverModelsInDirectory: model path parent.
	self assert: (manager modelNamed: 'model') identicalTo: model.
	self assert: model isLoaded.
	self assert: library liveModels size equals: 1
]

{ #category : 'tests' }
AILocalBackendTest >> testModelsWithTheSameFileNameGetDifferentNames [
	| other |
	other := manager loadModel: (self newFile: 'b/model.gguf') fullName.
	self deny: other name equals: model name.
	self assert: (manager modelNamed: model name) identicalTo: model.
	self assert: (manager modelNamed: other name) identicalTo: other
]

{ #category : 'tests' }
AILocalBackendTest >> testEmptyPromptIsAnError [
	self should: [ self ask: '' ] raise: Error.
	self assert: (self ask: 'hi') equals: 'ok'
]

{ #category : 'tests' }
AILocalBackendTest >> testCancellingDuringANativeCallIsSafe [
	"ChatPharo cancels by terminating the process, here at various moments of the answer."

	library answer: 'a long enough answer'.
	#( 1 4 9 14 ) do: [ :milliseconds |
		| process |
		process := [ self ask: 'hi' ] fork.
		(Delay forMilliseconds: milliseconds) wait.
		process terminate.
		self assert: (self ask: 'again') equals: 'a long enough answer'.
		self assert: library liveSamplers isEmpty ]
]
